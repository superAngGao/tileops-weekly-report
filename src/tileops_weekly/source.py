"""Conservative, data-only source enrichment. Unknown expressions stay unknown."""
from __future__ import annotations

import ast
import math
import operator
import re
from pathlib import Path

import yaml

from .common import DTYPES

UNKNOWN = object()
DTYPE_NAMES = set(DTYPES) | {"float64", "int8", "int16", "int32", "int64", "uint8", "bool",
                            "complex128", "float8_e4m3fnuz", "float8_e5m2fnuz", "float8_e8m0fnu"}


def literal(node, env):
    """Small AST interpreter: no imports, eval, source function execution, or tensors."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return env.get(node.id, node.id if node.id in DTYPE_NAMES else UNKNOWN)
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        if node.value.id == "torch" and node.attr in DTYPE_NAMES:
            return node.attr
        if node.value.id == "math" and node.attr in {"inf", "nan"}:
            return getattr(math, node.attr)
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) == 2:
            module, name = (literal(n, env) for n in node.args)
            if isinstance(module, str) and module.startswith("module:tileops.") and isinstance(name, str):
                return env.get(name, UNKNOWN)
        if (isinstance(node.func, ast.Attribute) and node.func.attr == "param"
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "pytest"):
            return {"__pytest_values__": [literal(n, env) for n in node.args],
                    "__pytest_id__": next((literal(kw.value, env) for kw in node.keywords
                                           if kw.arg == "id"), None)}
    if isinstance(node, (ast.List, ast.Tuple)):
        result = []
        for child in node.elts:
            value = literal(child.value if isinstance(child, ast.Starred) else child, env)
            if value is UNKNOWN:
                return UNKNOWN
            if isinstance(child, ast.Starred):
                if not isinstance(value, (list, tuple)):
                    return UNKNOWN
                result.extend(value)
            else:
                result.append(value)
        return result
    if isinstance(node, ast.Dict):
        keys = [literal(k, env) for k in node.keys]
        vals = [literal(v, env) for v in node.values]
        if any(v is UNKNOWN for v in keys):
            return UNKNOWN
        try:
            return dict(zip(keys, vals))
        except TypeError:
            return UNKNOWN
    if isinstance(node, ast.Subscript):
        value, key = literal(node.value, env), literal(node.slice, env)
        if value is not UNKNOWN and key is not UNKNOWN:
            try:
                return value[key]
            except (KeyError, IndexError, TypeError):
                pass
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = literal(node.operand, env)
        if isinstance(value, (float, int)):
            return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        a, b = literal(node.left, env), literal(node.right, env)
        operations = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
                      ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
        if type(node.op) in operations and isinstance(a, (int, float)) and isinstance(b, (int, float)):
            try:
                result = operations[type(node.op)](a, b)
                return result if abs(result) < 1e18 else UNKNOWN
            except (ArithmeticError, TypeError):
                return UNKNOWN
    return UNKNOWN


def expression(value, env):
    if not isinstance(value, str):
        return value
    try:
        return literal(ast.parse(value, mode="eval").body, env)
    except (SyntaxError, ValueError):
        return UNKNOWN


class SourceIndex:
    def __init__(self, root: Path):
        self.root = root
        self.ops = {}
        self.paths = {}
        self.modules = {}
        self.workloads = {}
        for path in sorted((root / "src/tileops/manifest/spec").glob("*.yaml")):
            if path.name == "types.yaml":
                continue
            entries = yaml.safe_load(path.read_text(encoding="utf-8"))
            if not isinstance(entries, dict):
                continue
            for name, entry in entries.items():
                if not isinstance(entry, dict) or "signature" not in entry:
                    continue
                if name in self.ops:
                    raise ValueError(f"Duplicate manifest operator: {name}")
                self.ops[name] = entry
                self.paths[name] = path.relative_to(root).as_posix()
                sig = entry["signature"]
                for row in entry.get("workloads", []):
                    for case in row.get("dtype_cases") or [{}]:
                        scope = {k: v.get("default") for k, v in sig.get("params", {}).items()
                                 if isinstance(v, dict) and "default" in v}
                        scope.update({k: v for k, v in row.items()
                                      if k not in {"dtype_cases", "label", "nightly"}})
                        scope.update(case)
                        suffix = [".".join(case[k]) if isinstance(case[k], list) else str(case[k])
                                  for k in sig.get("forall", {}) if k in case]
                        suffix += [scope[k] for k in sig.get("params", {})
                                   if isinstance(scope.get(k), str) and scope[k] in DTYPE_NAMES]
                        case_id = "-".join([row.get("label", ""), *suffix])
                        key = (name, case_id)
                        self.workloads.setdefault(key, []).append((row, case, scope))

    def parameters(self, op: str, case_id: str):
        matches = self.workloads.get((op, case_id), [])
        if len(matches) != 1:
            return {}, "unresolved", "unknown"
        row, case, scope = matches[0]
        sig = self.ops[op]["signature"]
        params = {"bindings": scope, "arguments": {k: scope[k] for k in sig.get("params", {})
                                                   if k in scope}, "inputs": {}}
        unresolved = []
        for name, spec in sig.get("inputs", {}).items():
            if not isinstance(spec, dict):
                unresolved.append(name)
                continue
            tensor = {}
            for field in ("shape", "dtype"):
                if field not in spec:
                    continue
                value = expression(spec[field], scope)
                if value is UNKNOWN:
                    tensor[field + "_expression"] = spec[field]
                    unresolved.append(f"{name}.{field}")
                else:
                    tensor[field] = value
            params["inputs"][name] = tensor
        dtype_values = []
        for k in sig.get("forall", {}):
            value = case.get(k)
            for v in value if isinstance(value, list) else [value]:
                if v in DTYPE_NAMES if isinstance(v, str) else False:
                    dtype_values.append(v)
        dtype_values.extend(v for k, v in params["arguments"].items()
                            if isinstance(v, str) and v in DTYPE_NAMES)
        values = sorted(set(dtype_values))
        dtype = DTYPES.get(values[0], values[0]) if len(values) == 1 else (
            "mixed[" + "+".join(values) + "]" if values else "unknown")
        params["unresolved_expressions"] = unresolved
        return params, "manifest_bindings" if unresolved else "manifest_resolved", dtype

    def module(self, classname):
        parts = classname.split(".")
        while parts:
            path = self.root.joinpath(*parts).with_suffix(".py")
            if path.is_file():
                if path not in self.modules:
                    tree = ast.parse(path.read_text(encoding="utf-8"))
                    env = {name: name for name in self.ops}
                    functions = {}
                    for node in tree.body:
                        if isinstance(node, ast.Import):
                            for alias in node.names:
                                if alias.asname:
                                    env[alias.asname] = "module:" + alias.name
                        if isinstance(node, ast.ImportFrom):
                            for alias in node.names:
                                if alias.name in self.ops:
                                    env[alias.asname or alias.name] = alias.name
                        if isinstance(node, (ast.Assign, ast.AnnAssign)):
                            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                            val = literal(node.value, env)
                            for target in targets:
                                if isinstance(target, ast.Name) and val is not UNKNOWN:
                                    env[target.id] = val
                    for node in ast.walk(tree):
                        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            functions.setdefault(node.name, []).append(node)
                    self.modules[path] = (env, functions)
                return path, self.modules[path]
            parts.pop()
        return None, ({}, {})

    def associate(self, classname: str, test_name: str):
        path, (global_env, functions) = self.module(classname)
        name, _, parameter_id = test_name.partition("[")
        parameter_id = parameter_id.removesuffix("]")
        choices = functions.get(name, [])
        if len(choices) != 1:
            return [], {"method": "unresolved", "reason": "Test source missing or ambiguous"}, {}
        function = choices[0]
        env = dict(global_env)
        parameters = {}
        # Parameter selectors are accepted only when they uniquely match keys of a source
        # dictionary or a literal string list in this module. No filename -> all Ops fallback.
        keys = set()
        for value in global_env.values():
            if isinstance(value, dict):
                keys.update(k for k in value if isinstance(k, str))
            elif isinstance(value, list):
                keys.update(k for k in value if isinstance(k, str))
        selectors = [key for key in keys if re.search(
            r"(?:^|-)" + re.escape(key) + r"(?:-|$)", parameter_id)]
        for arg in function.args.args:
            if arg.arg in {"op_kind", "op_name", "opname", "name", "kind"} and len(selectors) == 1:
                env[arg.arg] = selectors[0]
                parameters[arg.arg] = selectors[0]
        # Literal Op class parameters can be rendered by pytest under their class names.
        for arg in function.args.args:
            if arg.arg in {"op_cls", "op_class", "op_kind", "op_name", "opname", "name", "kind"}:
                found = [op for op in self.ops if re.search(
                    r"(?:^|-)" + re.escape(op) + r"(?:-|$)", parameter_id)]
                if len(found) == 1:
                    env[arg.arg] = found[0]
                    parameters[arg.arg] = found[0]
        for decorator in function.decorator_list:
            if not (isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Attribute)
                    and decorator.func.attr == "parametrize" and len(decorator.args) >= 2):
                continue
            names = literal(decorator.args[0], global_env)
            values = literal(decorator.args[1], global_env)
            if isinstance(names, str):
                names = [v.strip() for v in names.split(",")]
            if not isinstance(names, list) or not isinstance(values, list):
                continue
            matched = []
            for value in values:
                if isinstance(value, dict) and isinstance(value.get("__pytest_id__"), str):
                    ident = value["__pytest_id__"]
                    if re.search(r"(?:^|-)" + re.escape(ident) + r"(?:-|$)", parameter_id):
                        matched.append(value["__pytest_values__"])
            if len(matched) == 1:
                for key, value in zip(names, matched[0]):
                    if value is not UNKNOWN and isinstance(value, (str, int, float, bool, type(None))):
                        env[key] = value
                        parameters[key] = value
        found = set()
        visited = set()

        def walk(fn, local, depth=0):
            identity = (fn.name, tuple((arg.arg, repr(local.get(arg.arg, UNKNOWN)))
                                       for arg in fn.args.args))
            if depth > 4 or identity in visited:
                return
            visited.add(identity)
            for node in ast.walk(fn):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.asname:
                            local[alias.asname] = "module:" + alias.name
            for node in ast.walk(fn):
                if isinstance(node, ast.Call):
                    called = literal(node.func, local)
                    if isinstance(called, str) and called in self.ops:
                        found.add(called)
                    if isinstance(node.func, ast.Name) and len(functions.get(node.func.id, [])) == 1:
                        helper = functions[node.func.id][0]
                        bound = dict(global_env)
                        for arg, value in zip(helper.args.args, node.args):
                            bound[arg.arg] = literal(value, local)
                        for kw in node.keywords:
                            if kw.arg:
                                bound[kw.arg] = literal(kw.value, local)
                        walk(helper, bound, depth + 1)
                # Handles helpers returning Op classes via dictionaries.
                if isinstance(node, ast.Subscript):
                    value = literal(node, local)
                    if isinstance(value, str) and value in self.ops:
                        found.add(value)
                    if isinstance(value, list):
                        found.update(v for v in value if isinstance(v, str) and v in self.ops)
        walk(function, env)
        provenance = {"method": "source_unique_candidate" if len(found) == 1 else "unresolved",
                      "source_file": path.relative_to(self.root).as_posix(),
                      "line": function.lineno, "candidates": sorted(found),
                      "scope": "source-declared test association; not a per-call execution trace"}
        return sorted(found) if len(found) == 1 else [], provenance, parameters
