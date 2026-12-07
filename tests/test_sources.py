"""Exercise orchestration against real report exports without network access."""
import shutil

import pytest
import yaml

from tileops_weekly import cli, sources
from tileops_weekly.common import read_json
from tileops_weekly.report import build
from tileops_weekly.sources.nvidia import adapter
from tileops_weekly.validate import validate
from tileops_weekly.weekly import load_config, run


def configuration(tmp_path, entries):
    path = tmp_path / 'sources.yml'
    path.write_text(yaml.safe_dump({'schema_version': 1, 'sources': entries}), encoding='utf-8')
    return path


def collector(monkeypatch, evidence):
    calls = []

    def collect(config, output_dir):
        calls.append((output_dir.name, config))
        mode = config.get('mode', 'ready')
        if mode == 'failed':
            raise RuntimeError('HTTP 403')
        if mode == 'unavailable':
            return sources.CollectionResult(output_dir, 'unavailable', 'Requested edition not published')
        shutil.copytree(evidence, output_dir, dirs_exist_ok=True)
        if mode == 'bad_export':
            (output_dir / 'bad_export').write_text('retained evidence')
        return sources.CollectionResult(output_dir)

    monkeypatch.setattr(adapter, 'collect', collect)
    return calls


def test_four_sources_order_isolation_and_offline_replay(evidence, tmp_path, monkeypatch):
    calls = collector(monkeypatch, evidence)
    config = configuration(tmp_path, [
        {'id': 'first', 'adapter': 'nvidia', 'label': 'First source'},
        {'id': 'denied', 'adapter': 'nvidia', 'options': {'mode': 'failed'}},
        {'id': 'missing', 'adapter': 'nvidia', 'options': {'mode': 'unavailable'}},
        {'id': 'last', 'adapter': 'nvidia', 'options_from_env': {'ref': 'TEST_SOURCE_REF'}},
    ])
    monkeypatch.setenv('TEST_SOURCE_REF', 'pinned-commit')
    raw, output = tmp_path / 'raw', tmp_path / 'report'
    monkeypatch.setattr('sys.argv', ['weekly', 'run', '--config', str(config),
                                    '--data-dir', str(raw), '--output', str(output)])
    assert cli.main() == 1  # Access failure is visible even though healthy sources render.
    assert [name for name, _ in calls] == ['first', 'denied', 'missing', 'last']
    assert calls[-1][1] == {'ref': 'pinned-commit'}
    receipts = read_json(raw / 'collection.json')['sources']
    assert [r['status'] for r in receipts] == ['ready', 'failed', 'unavailable', 'ready']
    bundle = read_json(output / 'bundle.json')
    assert [r['execution_id'] for r in bundle['executions']] == ['execution-1', 'execution-4']
    assert bundle['executions'][0]['label'] == 'First source'
    assert len(bundle['failures']) == 1 and bundle['failures'][0]['stage'] == 'collect'
    assert len(bundle['notices']) == 2
    assert validate(output)['valid']
    replay = tmp_path / 'replay'
    build([raw / name for name, _ in calls], replay, continue_on_error=True)
    assert len(calls) == 4  # Offline replay never invokes collection.
    assert (output / 'executions.csv').read_bytes() == (replay / 'executions.csv').read_bytes()


@pytest.mark.parametrize('failure', ['exception', 'broken_link'])
def test_export_failure_retains_evidence_and_next_source(evidence, tmp_path, monkeypatch, failure):
    collector(monkeypatch, evidence)
    original = adapter.export

    def export(raw, output, label):
        if (raw / 'bad_export').exists():
            if failure == 'broken_link':
                execution = original(raw, output, label)
                with (output / 'result.html').open('a', encoding='utf-8') as page:
                    page.write('<a href="missing.html">broken</a>')
                return execution
            output.mkdir(parents=True)
            (output / 'result.html').write_text('<a href="missing.html">partial</a>')
            raise ValueError('Malformed producer result')
        return original(raw, output, label)

    monkeypatch.setattr(adapter, 'export', export)
    config = configuration(tmp_path, [
        {'id': 'broken', 'adapter': 'nvidia', 'options': {'mode': 'bad_export'}},
        {'id': 'healthy', 'adapter': 'nvidia'},
    ])
    raw, output = tmp_path / 'raw', tmp_path / 'report'
    result = run(config, raw, output)
    assert len(result['executions']) == 1 and result['failures'][0]['stage'] == 'export'
    assert (raw / 'broken/bad_export').is_file()
    assert not (output / 'runs/execution-1').exists()
    assert validate(output)['valid']


def test_all_sources_unavailable_retains_diagnostics(evidence, tmp_path, monkeypatch):
    calls = collector(monkeypatch, evidence)
    config = configuration(tmp_path, [
        {'id': 'one', 'adapter': 'nvidia', 'options': {'mode': 'unavailable'}},
        {'id': 'two', 'adapter': 'nvidia', 'options': {'mode': 'failed'}},
    ])
    with pytest.raises(ValueError, match='No input'):
        run(config, tmp_path / 'raw', tmp_path / 'report')
    assert len(calls) == 2
    assert len(read_json(tmp_path / 'report/failures.json')['notices']) == 2
    assert (tmp_path / 'raw/collection.json').is_file()


@pytest.mark.parametrize('entries', [
    [{'id': '../escape', 'adapter': 'nvidia'}],
    [{'id': 'same', 'adapter': 'nvidia'}, {'id': 'same', 'adapter': 'ascend'}],
    [{'id': 'one', 'adapter': 'unknown'}],
])
def test_invalid_configuration_rejected_before_collection(tmp_path, entries):
    config = configuration(tmp_path, entries)
    with pytest.raises(ValueError):
        run(config, tmp_path / 'raw', tmp_path / 'report')
    assert not (tmp_path / 'raw').exists()


def test_occupied_destination_does_not_collect(evidence, tmp_path, monkeypatch):
    calls = collector(monkeypatch, evidence)
    config = configuration(tmp_path, [{'id': 'one', 'adapter': 'nvidia'}])
    output = tmp_path / 'report'
    output.mkdir()
    (output / 'keep').write_text('existing report')
    with pytest.raises(ValueError, match='empty'):
        run(config, tmp_path / 'raw', output)
    assert not calls and (output / 'keep').read_text() == 'existing report'


def test_empty_environment_override_preserves_source_default(tmp_path, monkeypatch):
    monkeypatch.setenv('TEST_SOURCE_REF', '')
    config = configuration(tmp_path, [{'id': 'one', 'adapter': 'nvidia',
        'options': {'ref': 'snapshots'}, 'options_from_env': {'ref': 'TEST_SOURCE_REF'}}])
    assert load_config(config)[0]['options']['ref'] == 'snapshots'
