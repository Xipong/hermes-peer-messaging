"""Exercise the stock plugin through real plugin discovery, unload, process queue and store."""
from copy import deepcopy
from importlib import import_module
from types import SimpleNamespace

import pytest

from hermes_cli.plugins import PluginContext, discover_plugins, get_plugin_manager
from test_local_delivery import install  # noqa: F401

pytestmark = pytest.mark.skipif(hasattr(PluginContext, 'register_tool_result_carrier'), reason='native host')


def _schema(inline=False):
    from agent.agent_init import _load_tools
    from agent.subagents.config import gateway_delegation_inline_scope
    agent = SimpleNamespace(platform='desktop', quiet_mode=True)
    with gateway_delegation_inline_scope(inline):
        _load_tools(agent, ['hermes-cli'], None)
    return next(t['function'] for t in agent.tools if t['function']['name'] == 'delegate_task')


def test_scoped_schema_reload_and_unload(install, tmp_path, monkeypatch):
    from agent import tool_executor
    from agent.runtime_scope import bind_profile_scope
    from tools import toolsets
    monkeypatch.delenv('HERMES_SINGLE_QUERY_SESSION', raising=False)
    runtime = import_module('peer-messaging.stock_runtime')
    for module, name in ((toolsets, runtime._SURFACE), (tool_executor, runtime._FLUSH)):
        fn = getattr(module, name)
        assert hasattr(fn, runtime._TAG), (name, runtime._known(module, name))
    first = toolsets.agent_tool_surface
    flush = tool_executor._flush_session_db_after_tool_progress
    fn = _schema()
    assert fn['parameters']['properties']['result_delivery']['enum'] == ['after_turn', 'inject']
    assert 'END YOUR TURN' not in fn['description']
    assert 'result_delivery' not in str(_schema(True))
    with bind_profile_scope(tmp_path / 'other'):
        assert 'result_delivery' not in str(_schema())
    discover_plugins(force=True)
    assert toolsets.agent_tool_surface.__wrapped__ is first.__wrapped__
    assert _schema() == fn
    assert get_plugin_manager().unload('peer-messaging')
    assert toolsets.agent_tool_surface is first.__wrapped__
    assert tool_executor._flush_session_db_after_tool_progress is flush.__wrapped__
    assert 'result_delivery' not in str(_schema())


def test_foreign_wrapper_is_never_overwritten_and_mail_survives(install, monkeypatch):
    from agent import tool_executor
    from tools import toolsets
    from tools.registry import registry
    surface = toolsets.agent_tool_surface.__wrapped__
    original = tool_executor._flush_session_db_after_tool_progress
    def foreign(*args, **kwargs):
        return original(*args, **kwargs)
    tool_executor._flush_session_db_after_tool_progress = foreign
    try:
        discover_plugins(force=True)
        assert tool_executor._flush_session_db_after_tool_progress is foreign
        assert toolsets.agent_tool_surface is surface
        assert registry.get_entry('peer_receive') is not None
        assert 'result_delivery' not in str(_schema())
        assert not original._peer_messaging_stock_v1.owners
    finally:
        tool_executor._flush_session_db_after_tool_progress = original.__wrapped__
    monkeypatch.setenv('HERMES_PEER_STOCK_BRIDGE', '0')
    discover_plugins(force=True)
    assert tool_executor._flush_session_db_after_tool_progress is original.__wrapped__
    assert 'result_delivery' not in str(_schema())


@pytest.fixture
def rig(install, monkeypatch):
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent
    from terminal_backends.process_registry import ProcessRegistry, ProcessSession
    registry = ProcessRegistry()
    registry._completions_restored = True
    monkeypatch.setattr('terminal_backends.process_registry.process_registry', registry)
    store = open_persistence(profile_scope(home=install))
    with (install / 'config.yaml').open('a', encoding='utf-8') as config:
        config.write('model:\n  context_length: 65536\n')
    agent = AIAgent(session_db=store, persistence=store, platform='cli', session_id='sender',
                    model='test-model', provider='openai-compat', api_key='test',
                    base_url='http://127.0.0.1:1/v1', max_iterations=4,
                    quiet_mode=True, skip_context_files=True, skip_memory=True)
    agent._current_turn_id = 'active'
    agent._process_owner_task_ids = {'own'}
    agent._notification_config = {}
    def finish(ident, owner='own'):
        session = ProcessSession(id=ident, command='run', owner_task_id=owner, session_key='sender',
                                 notify_on_complete=True, output_buffer='OUTPUT ' + ident)
        registry._running[ident] = session
        registry._finish_exited(session, 7)
    try:
        yield agent, registry, finish
    finally:
        agent.close()
        store.close()


def _rows():
    return [{'role': 'user', 'content': 'run'},
            {'role': 'assistant', 'tool_calls': [
                {'id': ident, 'type': 'function', 'function': {'name': 'read_file', 'arguments': '{}'}}
                for ident in ('first', 'second')]},
            {'role': 'tool', 'name': 'read_file', 'tool_call_id': 'first', 'content': 'initial'},
            {'role': 'tool', 'name': 'read_file', 'tool_call_id': 'second', 'content': 'final'}]


def test_process_batch_and_watch_only_on_final_new_row(rig):
    from agent.tool_executor import _flush_session_db_after_tool_progress as flush
    from tests.fixtures.storage_read import transcript_rows
    agent, registry, finish = rig
    finish('foreign', 'other')
    finish('one')
    finish('two')
    registry.completion_queue.put(dict(type='watch_match', event_id='w1', owner_task_id='own',
                                      session_id='watch', output='watched output', pattern='watched'))
    rows = _rows()
    last = rows.pop()
    assert flush(agent, rows, stage='tool result read_file')
    assert registry.completion_queue.qsize() == 4
    prefix = deepcopy(rows)
    rows.append(last)
    assert flush(agent, rows, stage='tool result read_file')
    assert rows[:-1] == prefix
    text = last['content']
    assert all(text.count(value) == 1 for value in ('OUTPUT one', 'OUTPUT two', 'watched output'))
    assert 'foreign' not in text and 'exit code 7' in text
    assert transcript_rows(agent.persistence, agent.session_id)[-1]['content'] == text
    assert registry.is_completion_consumed('one') and registry.is_completion_consumed('two')
    finish('late')
    assert flush(agent, rows, stage='tool result read_file')
    assert last['content'] == text
    assert [event['session_id'] for event in registry.completion_queue.queue] == ['foreign', 'late']


@pytest.mark.parametrize('outcome', ['failure', 'missing', 'changed', 'interrupt', 'ahead', 'disabled', 'budget'])
def test_no_receipt_means_no_consumption(rig, monkeypatch, outcome):
    from agent import tool_executor
    agent, registry, finish = rig
    finish('work')
    rows = _rows()
    seen = []
    def write(batch):
        seen.append(batch[3]['content'])
        if outcome == 'changed':
            batch[-1].update(content='different', _db_persisted=True, _row_id=42)
        return outcome != 'failure'
    monkeypatch.setattr(agent, '_flush_messages_to_session_db', write)
    if outcome == 'interrupt':
        agent._interrupt_requested = True
    if outcome == 'disabled':
        agent._notification_config = {'display': {'background_process_notifications': 'off'}}
    if outcome == 'budget':
        monkeypatch.setattr(tool_executor, '_budget_for_agent', lambda _: SimpleNamespace(default_result_size=10, turn_budget=20))
    ok = tool_executor._flush_session_db_after_tool_progress(agent, rows, stage='tool result read_file',
                                                           ahead=({'role': 'tool'},) if outcome == 'ahead' else ())
    assert ok == (outcome != 'failure')
    assert len(seen) == 1
    assert ('OUTPUT work' in seen[0]) == (outcome in ('failure', 'missing', 'changed'))
    assert rows[-1]['content'] == ('different' if outcome == 'changed' else 'final')
    assert not registry.is_completion_consumed('work')
    assert [e['session_id'] for e in registry.completion_queue.queue] == ['work']


def test_failed_dispatch_carrier_defers_its_token_without_losing_the_group(rig, monkeypatch):
    import json
    import time
    from agent import tool_executor
    from agent.subagents import background as bg
    from hermes_cli.lifecycle import invoke_hook

    agent, registry, _ = rig
    uid = bg._new_delegation_id()
    record = dict(delegation_id=uid, goal='audit', goals=['audit'], role='leaf', model='test',
                  session_key='sender', parent_session_id='sender', status='running', is_batch=True,
                  dispatched_at=time.time(), completed_at=None, origin_ui_session_id='', origin_session_id='')
    bg._persist_dispatch(record)
    bg._push_completion_event(record, {'results': [dict(task_index=0, status='completed',
                                                          summary='ROLLBACK_PROBE', duration_seconds=1)]}, 'completed')
    dispatch = json.dumps(dict(status='dispatched', mode='background', delegation_id=uid))
    invoke_hook('transform_tool_result', tool_name='delegate_task', result=dispatch, args={'result_delivery': 'inject'},
                session_id='sender', turn_id='active', api_request_id='req', tool_call_id='deleg')
    rows = _rows()
    seen = []
    def failed(batch):
        seen.append(batch[-1]['content'])
        batch[-1]['content'] += '\n\nBudget notice'
        return False
    monkeypatch.setattr(agent, '_flush_messages_to_session_db', failed)
    assert not tool_executor._flush_session_db_after_tool_progress(agent, rows, stage='tool result read_file')
    assert len(seen) == 1 and 'ROLLBACK_PROBE' in seen[0]
    assert rows[-1]['content'] == 'final\n\nBudget notice'
    assert registry.completion_queue.qsize() == 1
    event = registry.completion_queue.get_nowait()
    assert event['delegation_id'] == uid
    record = bg.get_durable_delegation(uid)
    assert (record['delivery_state'], record['delivery_attempts']) == ('pending', 0)
    claim = bg.claim_event_delivery(event, 'ordinary-after-turn')
    assert claim and bg.complete_completion_delivery(uid, claim)


def test_dispatch_preserves_other_warnings():
    import json
    from hermes_constants import hermes_home_key
    results = import_module('peer-messaging.stock_results').ReadyResults(hermes_home_key())
    handle = dict(status='dispatched', mode='background', delegation_id='d1',
                  _warning='previous\ntypo, result_delivery: not a parameter of delegate_task and was probably ignored. Valid parameters: tasks.')
    answer = results.dispatched(session_id='s', turn_id='t', args={'result_delivery': 'inject'}, result=json.dumps(handle))
    warning = json.loads(answer)['_warning']
    assert warning.startswith('previous\ntypo: ') and 'result_delivery' not in warning
