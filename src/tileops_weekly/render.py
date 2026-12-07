"""Self-contained HTML: no CDN, fetch requests, or executable evidence content."""
from __future__ import annotations

import html
import math
from pathlib import Path

from .common import CSV_DTYPES

STYLE = """
:root{font-family:Inter,Segoe UI,Arial,sans-serif;color:#162936;background:#f3f6f8;font-size:14px}
*{box-sizing:border-box}body{margin:0;padding:30px;max-width:1800px;margin-inline:auto}
h1{font-size:30px;letter-spacing:-.7px;margin:10px 0}h2{font-size:20px;margin-top:26px}
.eyebrow{font-size:12px;font-weight:700;letter-spacing:2px;color:#347d7d;text-transform:uppercase}
.muted{color:#627582}a{color:#086c82;text-decoration:none}a:hover{text-decoration:underline}
.hero,.card{background:white;border:1px solid #dae4ea;border-radius:14px;padding:22px;margin-bottom:18px}
.hero{border-top:5px solid #167e83}.notice{background:#fff6df;border:1px solid #ead9a8;border-radius:8px;padding:12px 16px;line-height:1.6}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:14px;margin:18px 0}
.stat{font-size:28px;font-weight:700;margin:6px 0}.toolbar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:18px 0}
input,select,button{font:inherit;border:1px solid #c3d3dc;border-radius:7px;padding:9px 12px;background:#fff;color:inherit}
input{min-width:250px}button{cursor:pointer}button[aria-selected=true]{background:#126e77;color:#fff;border-color:#126e77}
.scroll{overflow:auto;border:1px solid #d8e2e8;border-radius:10px;background:white;max-height:72vh}
table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:10px 12px;border-bottom:1px solid #e5ecf0;vertical-align:top}
th{background:#edf3f6;white-space:nowrap;font-size:12px;position:sticky;top:0;z-index:2}
tr:hover td{background:#f4fafb}.op{font-weight:600;white-space:nowrap}.good{color:#087654}.bad{color:#b13d36}
.note{min-width:240px;max-width:440px;font-size:12px;color:#627582}.env th{width:190px;position:static}
pre{white-space:pre-wrap;overflow-wrap:anywhere}code{font-family:Consolas,monospace}iframe{width:100%;height:85vh;border:0;border-radius:12px;background:#f3f6f8}
.links{line-height:2}.pill{display:inline-block;padding:4px 8px;border-radius:5px;background:#eaf2f5;font-size:12px;margin-right:6px}
@media(max-width:650px){body{padding:12px}h1{font-size:24px}.hero,.card{padding:15px}}
"""


def esc(value):
    return html.escape(str(value), quote=True)


def num(value):
    return f"{value:.3f}" if isinstance(value, (int, float)) and math.isfinite(value) else "—"


def document(title, content, script=""):
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{esc(title)}</title><style>{STYLE}</style></head><body>{content}'
            f'<script>{script}</script></body></html>')


def status(value):
    css = "good" if value == "Passed" else "bad" if value in {"Failed", "Error", "Timeout"} else "muted"
    return f'<span class="{css}">{esc(value)}</span>'


def render_run(output: Path, summary, details, execution, *, columns=CSV_DTYPES):
    env = summary["env"]
    cards = ''.join(f'<div class="card"><div class="muted">{esc(k)}</div><div class="stat">{esc(v)}</div></div>'
                    for k, v in [("Operators", summary["total_ops"]),
                                 ("Correctness cases", execution["case_counts"]["accuracy"]),
                                 ("Benchmark cases", execution["case_counts"]["performance"]),
                                 ("Unassociated correctness", execution["unassociated_accuracy"])])
    ascend = execution.get("source_format") == "ascend950-weekly"
    if ascend:
        extra_links = ""
        notice = ("Ascend 950 producer measurements. Each case uses its fastest eligible baseline. "
                  "PerfAvg gives each available dtype mean equal weight. Logs contain producer-generated "
                  "case status and device timings.")
        if not execution["complete"]:
            notice += " The producer marked this snapshot incomplete."
    else:
        extra_links = (' · <a href="details/gaps.json">Information gaps</a> · '
                       '<a href="details/cases.json">All normalized cases</a>')
        notice = ("This report consumes existing results; it does not rerun tests. "
                  "Source-derived associations describe test intent. Stream availability is recorded in log_sources.json; "
                  "empty files alone do not establish availability. Performance averages use eligible workload arithmetic "
                  "means within each dtype, then equal-weight displayed dtype groups. Other dtypes remain in details. Passed describes execution, not speed.")
    body = ('<div class="hero"><div class="eyebrow">TileOPs · Nightly evidence / Weekly report</div>'
            f'<h1>{esc(execution["label"])}</h1><p class="muted">Source commit '
            f'<code>{esc(execution["source_commit"][:12])}</code> · Run {esc(execution["run_id"])}'
            '</p><div class="links"><a href="result.csv">Operator CSV</a> · '
            f'<a href="summary.json">Summary JSON</a> · <a href="execution.json">Provenance</a>{extra_links}</div></div>'
            f'<div class="notice">{esc(notice)}</div>'
            f'<div class="cards">{cards}</div><details class="card"><summary>Environment and source</summary>'
            '<table class="env">' + ''.join(f'<tr><th>{esc(k)}</th><td>{esc(v)}</td></tr>'
                                            for k, v in env.items()) + '</table></details>'
            '<div class="toolbar"><input id="search" aria-label="Search operators" placeholder="Find an operator…">'
            '<select id="filter" aria-label="Filter operators"><option value="all">All operators</option>'
            '<option value="issues">Failed / missing results</option><option value="slow">Below baseline</option>'
            '</select><span id="count" class="muted"></span></div>')
    headers = ["#", "Operator", "Accuracy", "Pass / fail / skip", "Performance", *columns,
               "PerfAvg · arithmetic", "Notes"]
    rows = []
    for i, (op, item) in enumerate(summary["result"].items(), 1):
        acc, perf = item["accuracy"], item["performance"]
        ext = details[op]
        values = [str(i), f'<a class="op" href="{esc(ext["directory"])}/details.html">{esc(op)}</a>',
                  status(acc["status"]), f'{acc["passed"]} / {acc["failed"]} / {acc["skipped"]}',
                  status(perf["status"])]
        for dtype in columns:
            speed = perf["data"].get(dtype, {}).get("speedup")
            css = "muted" if speed is None else "bad" if speed < 1 else "good"
            values.append(f'<span class="{css}">{num(speed)}</span>')
        values += [num(ext["average"]), '<details><summary>Evidence notes</summary>'
                   + esc(acc.get("note") or perf.get("note") or "") + '</details>']
        issue = acc["status"] not in {"Passed", "Skipped"} or perf["status"] not in {"Passed", "Skipped"}
        slow = ext["average"] is not None and ext["average"] < 1
        cells = ''.join(f'<td>{v}</td>' if j != len(values)-1 else f'<td class="note">{v}</td>'
                        for j, v in enumerate(values))
        rows.append(f'<tr data-name="{esc(op.lower())}" data-issue="{int(issue)}" data-slow="{int(slow)}">{cells}</tr>')
        links = ' · '.join(f'<a href="{s}_{k}.{e}">{s} {k}</a>' for s in ("accuracy", "performance")
                           for k, e in (("result", "json"), ("stdout", "log"), ("stderr", "log")))
        perf_rows = []
        for reading in ext["readings"]:
            values = [reading.get("workload_id"), reading["dtype"], reading["outcome"],
                      num(reading["candidate"].get("device_busy_ms")),
                      reading["baseline"]["tag"] if reading["baseline"] else "—",
                      num(reading["speedup"]), reading["parameter_status"], reading["ratio_reason"] or ""]
            perf_rows.append('<tr>' + ''.join(f'<td>{esc(v)}</td>' for v in values) + '</tr>')
        extra_details = "" if ascend else (
            '<p><a href="accuracy_status.log">Accuracy status lines</a> · '
            '<a href="performance_combined.log">Performance combined log excerpts</a> · '
            '<a href="log_sources.json">Log provenance</a> · <a href="cases.json">Cases and associations</a></p>')
        page = (f'<p><a href="../result.html">← All operators</a></p><div class="hero">'
                f'<div class="eyebrow">Operator evidence</div><h1>{esc(op)}</h1><div class="links">{links}</div>'
                f'{extra_details}</div>'
                f'<div class="notice">{esc(acc.get("note") or perf.get("note") or "See provenance for evidence scope.")}</div>'
                '<h2>Benchmark workloads</h2><div class="scroll"><table><thead><tr>'
                + ''.join(f'<th>{x}</th>' for x in ["Workload", "Dtype", "Outcome", "Busy ms", "Baseline",
                                                    "Speedup", "Parameters", "Reason"])
                + '</tr></thead><tbody>' + ''.join(perf_rows) + '</tbody></table></div>')
        (output / ext["directory"] / "details.html").write_text(document(op, page), encoding="utf-8")
    body += '<div class="scroll"><table><thead><tr>' + ''.join(f'<th>{esc(h)}</th>' for h in headers)
    body += '</tr></thead><tbody id="rows">' + ''.join(rows) + '</tbody></table></div>'
    script = """function filterRows(){let q=document.querySelector('#search').value.toLowerCase();let f=document.querySelector('#filter').value;let n=0;document.querySelectorAll('#rows tr').forEach(r=>{r.hidden=!(r.dataset.name.includes(q)&&(f==='all'||f==='issues'&&r.dataset.issue==='1'||f==='slow'&&r.dataset.slow==='1'));if(!r.hidden)n++;});document.querySelector('#count').textContent=n+' operators';}document.querySelector('#search').addEventListener('input',filterRows);document.querySelector('#filter').addEventListener('change',filterRows);filterRows();"""
    (output / "result.html").write_text(document(execution["label"], body, script), encoding="utf-8")


def render_bundle(output: Path, entries, notices=()):
    messages = "".join(f'<p class="notice">{esc(note)}</p>' for note in notices)
    tabs = ''.join(f'<button role="tab" aria-selected="{str(i==0).lower()}" data-src="{esc(e["path"])}/result.html">{esc(e["label"])}</button>'
                   for i, e in enumerate(entries))
    body = ('<div class="hero"><div class="eyebrow">TileOPs · Weekly observatory</div>'
            '<h1>TileOPs Weekly Report</h1><p class="muted">Independent reporting from '
            'published Nightly runs. Each tab retains its own environment, results and provenance.</p>'
            '<a href="bundle.json">Bundle index</a> · <a href="executions.csv">Execution CSV</a> · '
            '<a href="validation.json">Package validation</a></div>'
            f'{messages}<div class="toolbar" role="tablist">{tabs}</div>'
            f'<iframe id="report" title="Selected Nightly report" src="{esc(entries[0]["path"])}/result.html"></iframe>')
    script = """document.querySelectorAll('[role=tab]').forEach(b=>b.addEventListener('click',()=>{document.querySelectorAll('[role=tab]').forEach(x=>x.setAttribute('aria-selected',String(x===b)));document.querySelector('#report').src=b.dataset.src;}));"""
    (output / "result.html").write_text(document("TileOPs Weekly Report", body, script), encoding="utf-8")
