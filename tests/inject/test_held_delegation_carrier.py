"""A formatted carrier retains queue ownership until the durable claim."""

from importlib import import_module
import queue
import threading
import time
from types import SimpleNamespace

import pytest
from persistence_assembly import open_persistence, profile_scope


@pytest.mark.parametrize("format_fails", [False, True], ids=["claimed", "requeued"])
def test_tool_carrier_holds_dequeued_copy_until_claim_or_requeue(tmp_path, monkeypatch, format_fails):
    """An old queued completion is still live while the carrier formats it before taking its DB claim."""
    inject = import_module("peer-messaging.delegation_inject")
    from tests.waiting import wait_until
    from agent.subagents import background as ad
    from agent.completion_notices import rendering as notifications

    registry = SimpleNamespace(completion_queue=queue.Queue(), completion_routing_lock=threading.RLock())
    monkeypatch.setattr("terminal_backends.process_registry.process_registry", registry)
    scope = profile_scope(home=tmp_path)
    monkeypatch.setattr(ad, "_scope", lambda: scope)
    agent = SimpleNamespace(session_id="parent", _active_turn_id="turn-current",
                            _pending_delegation_inject_claims=[], _session_messages=[])
    messages = [{"role": "tool", "tool_call_id": "tc", "content": "foreground result"}]
    sweep_queue = queue.Queue()
    reoffers = []
    formatter = notifications._format_async_delegation

    def _format(event):
        reoffers.append(ad.sweep_orphaned_completions(sweep_queue, now=sweep_now))
        if format_fails:
            raise ValueError("formatting failed")
        return formatter(event)

    ad._reset_for_tests()
    try:
        handle = ad.dispatch_async_delegation(
            goal="inspect", context=None, toolsets=None, role="leaf", model="synthetic",
            session_key="parent", parent_session_id="parent", parent_turn_id="turn-current",
            result_delivery="inject", runner=lambda: {"status": "completed", "summary": "inspection result"})
        assert handle["status"] == "dispatched"
        wait_until(lambda: ad.active_count() == 0, timeout=10, what="delegation publication")
        # Advance only the sweep's clock: persistence keeps its native writer and
        # real timestamps, while both sweeps observe a row older than a claim lease.
        sweep_now = time.time() + ad._CLAIM_LEASE_S + 1
        with open_persistence(scope) as store:
            candidate, = store.coordination.list_orphan_completions(now=sweep_now)
        assert candidate.delegation_id == handle["delegation_id"]
        assert candidate.updated_at < sweep_now - ad._CLAIM_LEASE_S
        queued_event, = list(registry.completion_queue.queue)
        assert ad.sweep_orphaned_completions(sweep_queue, now=sweep_now) == 0  # queued control
        monkeypatch.setattr(notifications, "_format_async_delegation", _format)

        attached = inject.attach_ready_injects_to_tool_results(agent, messages, 1)

        assert reoffers == [0]
        assert sweep_queue.empty()
        assert not ad._held_copies
        assert attached == (0 if format_fails else 1)
        if format_fails:
            assert messages[0]["content"] == "foreground result"
            assert list(registry.completion_queue.queue) == [queued_event]
        else:
            assert "inspection result" in messages[0]["content"]
            assert registry.completion_queue.empty()
            entry, = agent._pending_delegation_inject_claims
            assert ad.get_event_delivery_claim_status(entry["event"], entry["claim_id"]) == ("pending", True)
    finally:
        inject.release_pending_injects(agent, messages)
        heartbeat = getattr(agent, "_delegation_inject_claim_heartbeat", None)
        if heartbeat:
            heartbeat["stop"].set()
            heartbeat["thread"].join(timeout=10)
        ad._reset_for_tests()