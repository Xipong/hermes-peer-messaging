"""Ready-result carriers share gateway queue reservations without hiding evidence."""

from importlib import import_module
import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

from tests.gateway.test_completion_delivery import (
    isolated_registry, _distinct_async_event, _persist_pending_completion, _runner,
)


def _pause_after_dequeue(monkeypatch, registry, event, dequeued, resume):
    # Both consumers now take a held snapshot under the shared routing lock.
    from agent.completion_notices import awaiting
    original = awaiting.take_ready

    def paused(queue, timeout):
        batch = original(queue, timeout)
        if queue is registry.completion_queue and batch:
            assert batch[0]["delegation_id"] == event["delegation_id"]
            dequeued.set()
            assert resume.wait(timeout=5)
        return batch

    monkeypatch.setattr(awaiting, "take_ready", paused)


def test_gateway_dequeue_cannot_hide_ready_inject_from_active_tool_boundary(
    monkeypatch, isolated_registry,
):
    """The gateway must requeue an active-turn inject before releasing routing ownership.

    Pause the real gateway classifier after it has dequeued the event while holding
    the shared reservation.  The tool-boundary drain must block, then observe and
    claim the event immediately after the gateway restores it to the queue.
    """
    acknowledge_pending_injects = import_module("peer-messaging.delegation_inject").acknowledge_pending_injects
    attach_ready_injects_to_tool_results = import_module("peer-messaging.delegation_inject").attach_ready_injects_to_tool_results

    event = _distinct_async_event("deleg_active_boundary")
    event.update({
        "parent_session_id": "parent-session",
        "parent_turn_id": "turn-active",
        "result_delivery": "inject",
    })
    _persist_pending_completion(event)
    isolated_registry.completion_queue.put(dict(event))

    adapter = SimpleNamespace(handle_message=AsyncMock())
    runner = _runner(adapter)
    active_parent = SimpleNamespace(
        session_id="parent-session",
        _active_turn_id="turn-active",
        _pending_delegation_inject_claims=[],
        _session_messages=[],
    )
    runner._running_agents = {event["session_key"]: active_parent}

    gateway_dequeued = threading.Event()
    release_gateway = threading.Event()
    _pause_after_dequeue(monkeypatch, isolated_registry, event, gateway_dequeued, release_gateway)
    reserved: list[list[dict]] = []
    gateway_thread = threading.Thread(
        target=lambda: reserved.append(
            asyncio.run(runner._reserve_idle_async_delegation_events(isolated_registry))
        )
    )
    gateway_thread.start()
    assert gateway_dequeued.wait(timeout=2)

    messages = [{"role": "tool", "tool_call_id": "tc", "content": "foreground result"}]
    attached: list[int] = []
    attach_done = threading.Event()

    def attach():
        attached.append(attach_ready_injects_to_tool_results(active_parent, messages, 1))
        attach_done.set()

    attach_thread = threading.Thread(target=attach)
    attach_thread.start()
    assert not attach_done.wait(timeout=0.05)  # blocked by the gateway's routing reservation

    release_gateway.set()
    gateway_thread.join(timeout=2)
    attach_thread.join(timeout=2)
    assert not gateway_thread.is_alive()
    assert not attach_thread.is_alive()
    assert reserved == [[]]
    assert attached == [1]
    assert "Result for deleg_active_boundary" in messages[0]["content"]
    adapter.handle_message.assert_not_awaited()

    messages[0]["_db_persisted"] = True
    assert acknowledge_pending_injects(active_parent) == 1
    active_parent._delegation_inject_claim_heartbeat["thread"].join(timeout=1)


def test_watch_drain_cannot_hide_ready_inject_from_active_tool_boundary(
    monkeypatch, isolated_registry,
):
    """The watch-only queue pass shares the same routing reservation.

    It legitimately removes an async event only to put it back.  Pause between
    those operations and prove the current-turn drain waits for the requeue
    rather than observing an empty safe boundary.
    """
    acknowledge_pending_injects = import_module("peer-messaging.delegation_inject").acknowledge_pending_injects
    attach_ready_injects_to_tool_results = import_module("peer-messaging.delegation_inject").attach_ready_injects_to_tool_results

    event = _distinct_async_event("deleg_watch_boundary")
    event.update({
        "parent_session_id": "parent-session",
        "parent_turn_id": "turn-active",
        "result_delivery": "inject",
    })
    _persist_pending_completion(event)
    isolated_registry.completion_queue.put(dict(event))

    runner = _runner(SimpleNamespace(handle_message=AsyncMock()))
    runner._load_background_notifications_mode = lambda: "off"
    active_parent = SimpleNamespace(
        session_id="parent-session",
        _active_turn_id="turn-active",
        _pending_delegation_inject_claims=[],
        _session_messages=[],
    )

    watch_dequeued = threading.Event()
    release_watch = threading.Event()

    _pause_after_dequeue(monkeypatch, isolated_registry, event, watch_dequeued, release_watch)
    drain_done = threading.Event()

    def drain_watch():
        asyncio.run(runner._drain_watch_notifications(isolated_registry.completion_queue))
        drain_done.set()

    watch_thread = threading.Thread(target=drain_watch)
    watch_thread.start()
    assert watch_dequeued.wait(timeout=2)

    messages = [{"role": "tool", "tool_call_id": "tc", "content": "foreground result"}]
    attached: list[int] = []
    attach_done = threading.Event()

    def attach():
        attached.append(attach_ready_injects_to_tool_results(active_parent, messages, 1))
        attach_done.set()

    attach_thread = threading.Thread(target=attach)
    attach_thread.start()
    assert not attach_done.wait(timeout=0.05)

    release_watch.set()
    watch_thread.join(timeout=2)
    attach_thread.join(timeout=2)
    assert drain_done.is_set()
    assert not watch_thread.is_alive()
    assert not attach_thread.is_alive()
    assert attached == [1]
    assert "Result for deleg_watch_boundary" in messages[0]["content"]

    messages[0]["_db_persisted"] = True
    assert acknowledge_pending_injects(active_parent) == 1
    active_parent._delegation_inject_claim_heartbeat["thread"].join(timeout=1)
