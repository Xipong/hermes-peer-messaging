"""One stock Hermes turn: real tool dispatch, completion queue and SQLite receipts."""
import json
from copy import deepcopy
from importlib import import_module
from queue import Queue
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from hermes_cli.plugins import PluginContext
from persistence.conversation.messages import TranscriptRead
from persistence_assembly import open_persistence, profile_scope
from test_local_delivery import install  # noqa: F401


@pytest.fixture
def stock_host(monkeypatch):
    if hasattr(PluginContext, 'register_tool_result_carrier'):
        pytest.skip('Native carrier hosts have their own integration tests')
    from agent import tool_executor
    from tools import toolsets

    runtime = import_module('peer-messaging.stock_runtime')
    for module, name in ((toolsets, runtime._SURFACE), (tool_executor, runtime._FLUSH)):
        if not hasattr(getattr(module, name, None), runtime._TAG) and not runtime._known(module, name):
            pytest.skip('Unreviewed Hermes tool boundary')
    monkeypatch.delenv('HERMES_SINGLE_QUERY_SESSION', raising=False)
    monkeypatch.delenv('HERMES_PEER_STOCK_BRIDGE', raising=False)


@pytest.fixture
def workers(stock_host, install, monkeypatch):
    from agent.subagents import background, spawn
    from terminal_backends.process_registry import process_registry

    # Keep the actual batch workers, registry, queue producer and persistence. Only
    # inference is synthetic. No child can finish on the dispatch result itself.
    release = Event()
    completions = Queue()
    monkeypatch.setattr(process_registry, 'completion_queue', completions)

    def build_child(task_index, **kwargs):
        return MagicMock(_delegate_role='leaf', _subagent_id=f'child-{task_index}')

    def run_child(task_index, **kwargs):
        assert release.wait(10), 'Parent did not receive a background dispatch'
        return dict(task_index=task_index, status='completed', summary=f'CHILD_ANSWER_{task_index}',
                    api_calls=1, duration_seconds=0.1, model='test/model', exit_reason='completed')

    credentials = dict.fromkeys(('provider', 'base_url', 'api_key', 'api_mode', 'command', 'args'))
    monkeypatch.setattr('agent.subagents.routes._resolve_delegation_credentials',
                        lambda *a, **kw: {**credentials, 'model': 'test/model'})
    monkeypatch.setattr(spawn, '_build_child_agent', build_child)
    monkeypatch.setattr(spawn, '_run_single_child', run_child)
    monkeypatch.setattr('agent.process_bootstrap.OpenAI', MagicMock())
    with (install / 'config.yaml').open('a', encoding='utf-8') as config:
        config.write('delegation:\n  independent_completions: true\n'
                     'model:\n  context_length: 128000\nauxiliary:\n  title_generation:\n    enabled: false\n')
    try:
        yield release, completions
    finally:
        release.set()
        if background._executor is not None:
            background._executor.shutdown(wait=True)
        background._reset_for_tests()


def _response(call_id=None, name=None, **args):
    calls = None
    if name:
        fn = SimpleNamespace(name=name, arguments=json.dumps(args))
        calls = [SimpleNamespace(id=call_id, type='function', function=fn)]
    message = SimpleNamespace(content='' if calls else 'done', tool_calls=calls)
    choice = SimpleNamespace(message=message, finish_reason='tool_calls' if calls else 'stop')
    return SimpleNamespace(choices=[choice], model='test/model', usage=None)


@pytest.mark.parametrize('delivery', ['inject', 'after_turn'])
def test_grouped_background_results_ride_only_the_next_tool_when_requested(workers, install, delivery):
    from agent.subagents import background
    from run_agent import AIAgent

    release, completions = workers
    requests = []
    offered = []
    tasks = [{'goal': f'Check the example numbered {i}', 'group': group}
             for i, group in enumerate(('pair', 'pair', 'solo'))]

    def create(**kwargs):
        requests.append(deepcopy(kwargs['messages']))
        if len(requests) == 1:
            offered.extend(kwargs.get('tools', []))
            return _response('dispatch', 'delegate_task', tasks=tasks, result_delivery=delivery)
        if len(requests) == 2:
            release.set()
            # This wait is in the simulated provider, never in the agent or the
            # plugin. The parent now has independent work and two ready groups.
            with completions.not_empty:
                if not completions.not_empty.wait_for(lambda: len(completions.queue) >= 2, timeout=10):
                    return _response()
            return _response('work', 'read_file', path=str(install / 'config.yaml'))
        if len(requests) == 3:
            return _response('more', 'read_file', path=str(install / 'plugins' / 'peer-messaging' / 'plugin.yaml'))
        return _response()

    with open_persistence(profile_scope(home=install)) as store:
        agent = AIAgent(api_key='test-key', base_url='https://example.invalid/v1', provider='openai',
                        model='test/model', api_mode='chat_completions', platform='cli', session_id='sender',
                        enabled_toolsets=['delegation', 'file'], max_iterations=5, quiet_mode=True,
                        skip_context_files=True, skip_memory=True, session_db=store, persistence=store)
        agent.client = MagicMock()
        agent.client.chat.completions.create.side_effect = create
        agent._cached_system_prompt = 'You are helpful.'
        agent._disable_streaming = True
        agent.compression_enabled = agent.save_trajectories = False
        agent.tool_delay = 0
        try:
            result = agent.run_conversation('Delegate checks and continue independent work.')
            transcript = store.messages.read_transcript('sender', TranscriptRead())
        finally:
            agent.close()

    assert result['completed'] and len(requests) == 4, result
    receipt = json.loads(requests[1][-1]['content'])
    assert receipt.get('status') == 'dispatched', receipt
    assert [unit['task_indexes'] for unit in receipt['units']] == [[0, 1], [2]]
    schema = next(t['function'] for t in offered if t['function']['name'] == 'delegate_task')
    assert schema['parameters']['properties']['result_delivery']['enum'] == ['after_turn', 'inject']
    assert requests[2][:len(requests[1])] == requests[1]
    carrier = requests[2][-1]
    assert carrier['role'] == 'tool' and carrier['tool_call_id'] == 'work'
    assert 'independent_completions' in carrier['content']
    assert requests[3][-1]['tool_call_id'] == 'more'
    expected = 1 if delivery == 'inject' else 0
    for index in range(len(tasks)):
        marker = f'CHILD_ANSWER_{index}'
        assert carrier['content'].count(marker) == expected, carrier
        assert str(requests[3]).count(marker) == expected
        assert sum(str(row.content).count(marker) for row in transcript) == expected
    assert completions.qsize() == (0 if delivery == 'inject' else 2)
    state = ('delivered', 1) if delivery == 'inject' else ('pending', 0)
    for unit in receipt['units']:
        row = background.get_durable_delegation(unit['delegation_id'], home=install)
        assert (row['delivery_state'], row['delivery_attempts']) == state
    assert 'result_delivery' not in receipt.get('_warning', '')
