"""Worker delivery carriers keep the immutable parent over compression."""

from importlib import import_module
from types import SimpleNamespace
import pytest


@pytest.mark.parametrize('delivery', ['inject', 'after_turn'])
def test_worker_delegation_keeps_immutable_parent_across_verified_compression(tmp_path, monkeypatch, delivery):
    from tests.gateway.test_worker_delegation_inject import (
        _worker, _carrier, worker_delegation_handlers, AuthorityRefusal, transcript_rows, seed_session,
    )
    attach_ready_injects_to_tool_results = import_module("peer-messaging.delegation_inject").attach_ready_injects_to_tool_results
    acknowledge_pending_injects = import_module("peer-messaging.delegation_inject").acknowledge_pending_injects
    from agent.session_persistence import _db_flush_row, _db_flush_write
    from agent.subagents import background as ledger
    from terminal_backends.process_registry import process_registry
    import queue

    with _worker(tmp_path, monkeypatch, delivery=delivery, complete=False) as (
            persistence, db, store, remote, _faults, scope, event):
        for parent, child in [('parent', 'child'), ('child', 'grandchild')]:
            holder = 'compression-' + parent
            assert store.try_acquire_compression_lock(parent, holder)
            store.publish_compression_child(
                parent_session_id=parent, child_session_id=child, source='cli',
                messages=[{'role': 'user', 'content': 'compressed context'}], compression_lock_holder=holder)
        assert store.scope['session_id'] == 'grandchild'
        # The child finishes with the immutable parent/turn captured at dispatch.
        remote.complete(event, {'summary': 'EVIDENCE'})
        assert remote.status('deleg_owned')['state'] == 'pending'
        if delivery == 'after_turn':
            assert remote.claim('deleg_owned', 'ordinary-token')
            assert remote.ack('deleg_owned', 'ordinary-token')
            return

        monkeypatch.setattr(ledger, 'worker_ledger', lambda: remote)
        monkeypatch.setattr(process_registry, 'completion_queue', queue.Queue())
        process_registry.completion_queue.put(event)
        messages = _carrier()
        messages[-1]['content'] = 'original'
        messages[-1].pop('_delegation_delivery_claims')
        messages[-1].pop('display_metadata')
        agent = SimpleNamespace(session_id='grandchild', _active_turn_id='turn-current',
                                _session_db=store, _pending_delegation_inject_claims=[])
        assert attach_ready_injects_to_tool_results(agent, messages, 1) == 1
        heartbeat = agent._delegation_inject_claim_heartbeat
        heartbeat['stop'].set()
        heartbeat['thread'].join(timeout=2)
        rows = [_db_flush_row(agent, message, False) for message in messages]
        _db_flush_write(agent, rows, messages, messages)
        assert messages[-1]['_db_persisted'] is True
        handlers = worker_delegation_handlers('worker', scope['pid'], scope['birth'], None, None)
        assert db._execute_write(lambda conn: handlers['delegation.claim'](
            db, conn, 'grandchild', {'delegation_id': 'deleg_owned', 'claim_id': 'contender'})) == {'value': False}
        assert acknowledge_pending_injects(agent) == 1
        assert not agent._pending_delegation_inject_claims
        assert remote.status('deleg_owned')['state'] == 'delivered'
        with db._read_ctx() as conn:
            assert conn.execute('SELECT parent_session_id FROM async_delegations').fetchone()[0] == 'parent'

        # Already committed display metadata survives later compaction without
        # resurrecting transient token admission fields.
        assert store.try_acquire_compression_lock('grandchild', 'last-compression')
        store.publish_compression_child(
            parent_session_id='grandchild', child_session_id='great-grandchild', source='cli',
            messages=messages, compression_lock_holder='last-compression')
        assert remote.status('deleg_owned')['state'] == 'delivered'
        copies = [row for row in transcript_rows(persistence, 'great-grandchild') if row['role'] == 'tool']
        assert len(copies) == 1 and 'EVIDENCE' in copies[0]['content']

        seed_session(persistence, 'branch', source='cli', parent_session_id='parent',
                     model_config={'_branched_from': 'parent'})
        with pytest.raises(AuthorityRefusal, match='permission_denied'):
            db._execute_write(lambda conn: handlers['delegation.status'](
                db, conn, 'branch', {'delegation_id': 'deleg_owned', 'claim_id': ''}))