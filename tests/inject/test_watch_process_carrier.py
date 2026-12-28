"""The shared gateway drain and active local tool carrier arbitrate each watch identity."""

from importlib import import_module
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from test_process_completion_inject import _complete_messages, _rig
from tests.gateway import test_local_producer_admission as fixtures

gateway = fixtures.gateway


def _active(gateway, tmp_path, monkeypatch):
    agent, registry = _rig(tmp_path, monkeypatch)
    agent._session_db.close()
    agent._session_db = agent.persistence = gateway.primary.persistence
    agent.session_id = gateway.launch.session_id
    live = gateway.primary.sessions[agent.session_id]
    agent._process_owner_task_ids = {live.route}
    agent.platform = "cli"
    gateway.runner._running_agents[live.route] = agent
    event = gateway.process_event(gateway.primary, agent.session_id, "watch_match", event_id="match-1",
                                  owner_task_id=live.route, pattern="READY", output="READY evidence")
    return agent, registry, event


@pytest.mark.asyncio
async def test_drain_keeps_active_local_matches_visible_to_the_tool_boundary(gateway, tmp_path, monkeypatch):
    from agent.tool_executor import _flush_session_db_after_tool_progress
    from tools import process_completion_delivery as delivery
    agent, registry, event = _active(gateway, tmp_path, monkeypatch)
    gateway.runner._inject_watch_notification = AsyncMock(return_value=True)
    registry.completion_queue.put(event)
    await gateway.runner._drain_watch_notifications(registry.completion_queue)
    assert list(registry.completion_queue.queue) == [event]
    gateway.runner._inject_watch_notification.assert_not_awaited()
    messages = _complete_messages()
    assert _flush_session_db_after_tool_progress(agent, messages, stage="gateway active watch")
    assert "READY evidence" in messages[-1]["content"]
    assert delivery.delivered(registry, event)
    assert registry.completion_queue.empty()
    # A duplicate snapshot detached before the carrier's commit does not create another input.
    registry.completion_queue.put(dict(event))
    await gateway.runner._drain_watch_notifications(registry.completion_queue)
    gateway.runner._inject_watch_notification.assert_not_awaited()
    assert registry.completion_queue.empty()


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked", ["idle", "stop", "budget", "persistence", "too_large"])
async def test_unusable_boundary_does_not_starve_watch_fallback(gateway, tmp_path, monkeypatch, blocked):
    from agent.tool_executor import _flush_session_db_after_tool_progress
    from tools import process_completion_delivery as delivery
    agent, registry, event = _active(gateway, tmp_path, monkeypatch)
    if blocked == "too_large":
        registry.completion_queue.put(event)
        monkeypatch.setattr("agent.tool_executor._budget_for_agent",
                            lambda _: SimpleNamespace(default_result_size=32, turn_budget=64))
        assert _flush_session_db_after_tool_progress(agent, _complete_messages(), stage="oversized watch")
        assert list(registry.completion_queue.queue) == [event]
        registry.completion_queue.get_nowait()
    else:
        actions = {
            "idle": gateway.runner._running_agents.clear,
            "stop": lambda: setattr(agent, "_interrupt_requested", True),
            "budget": lambda: setattr(agent, "iteration_budget", SimpleNamespace(remaining=0)),
            "persistence": lambda: setattr(agent, "_incremental_persistence_failed", True),
        }
        actions[blocked]()
    gateway.runner._inject_watch_notification = AsyncMock(return_value=True)
    registry.completion_queue.put(event)
    await gateway.runner._drain_watch_notifications(registry.completion_queue)
    gateway.runner._inject_watch_notification.assert_awaited_once()
    assert registry.completion_queue.empty()
    assert delivery.delivered(registry, event)
    registry.completion_queue.put(dict(event))
    await gateway.runner._drain_watch_notifications(registry.completion_queue)
    gateway.runner._inject_watch_notification.assert_awaited_once()
    assert registry.completion_queue.empty()


@pytest.mark.asyncio
async def test_refused_fallback_releases_watch_claim_then_accepts_exactly_once(gateway, tmp_path, monkeypatch):
    from tools import process_completion_delivery as delivery
    _agent, registry, event = _active(gateway, tmp_path, monkeypatch)
    gateway.runner._running_agents.clear()
    gateway.runner._inject_watch_notification = AsyncMock(side_effect=[False, True])
    registry.completion_queue.put(event)
    await gateway.runner._drain_watch_notifications(registry.completion_queue)
    assert not delivery.delivered(registry, event)
    assert list(registry.completion_queue.queue) == [event]
    event.pop("_watch_next_retry_at")
    await gateway.runner._drain_watch_notifications(registry.completion_queue)
    assert delivery.delivered(registry, event)
    assert registry.completion_queue.empty()
    registry.completion_queue.put(deepcopy(event))
    await gateway.runner._drain_watch_notifications(registry.completion_queue)
    assert gateway.runner._inject_watch_notification.await_count == 2
    assert registry.completion_queue.empty()


@pytest.mark.asyncio
async def test_idle_fallback_admits_one_real_fifo_row_without_replay(gateway, tmp_path, monkeypatch):
    from tools import process_completion_delivery as delivery
    _agent, registry, event = _active(gateway, tmp_path, monkeypatch)
    gateway.runner._running_agents.clear()
    registry.completion_queue.put(event)
    await gateway.runner._drain_watch_notifications(registry.completion_queue)
    await gateway.settled(gateway.primary, gateway.launch.session_id, 1)
    [row] = gateway.rows(gateway.primary, gateway.launch.session_id)
    assert "READY evidence" in row.payload["text"]
    assert row.outcome == "completed"
    assert delivery.delivered(registry, event)
    registry.completion_queue.put(dict(event))
    await gateway.runner._drain_watch_notifications(registry.completion_queue)
    assert len(gateway.rows(gateway.primary, gateway.launch.session_id)) == 1
    assert registry.completion_queue.empty()


@pytest.mark.asyncio
@pytest.mark.parametrize("barrier", ["heartbeat", "deferred_match", "legacy_match"])
async def test_heartbeat_ahead_of_match_keeps_its_existing_delivery_order(gateway, tmp_path, monkeypatch, barrier):
    _agent, registry, event = _active(gateway, tmp_path, monkeypatch)
    preceding = dict(event, type="heartbeat", event_id="tick-1", seq=1, interval=60, elapsed=60)
    if barrier != "heartbeat":
        preceding = dict(event, event_id="earlier-match")
        if barrier == "deferred_match":
            preceding["_process_boundary_deferred"] = True
        else:
            preceding.pop("event_id")
    gateway.runner._inject_watch_notification = AsyncMock(return_value=True)
    registry.completion_queue.put(preceding)
    registry.completion_queue.put(event)
    await gateway.runner._drain_watch_notifications(registry.completion_queue)
    assert [call.args[1]["type"] for call in gateway.runner._inject_watch_notification.await_args_list] == [
        preceding["type"], "watch_match"]
    assert registry.completion_queue.empty()


@pytest.mark.asyncio
@pytest.mark.parametrize("profile", ["primary", "secondary"])
async def test_watch_reservation_keeps_the_owners_whole_profile_scope(gateway, tmp_path, monkeypatch, profile):
    process_inject = import_module("peer-messaging.process_inject")
    from hermes_constants import get_hermes_home
    from hermes_scope import current_scope, current_state
    from terminal_backends.terminal_scope import get_terminal_scope

    agent, registry, _event = _active(gateway, tmp_path, monkeypatch)
    authority = getattr(gateway, profile)
    session = gateway.create(authority, gateway.connect(authority), "scoped-watch", "cli")
    live = authority.sessions[session.session_id]
    agent.session_id = session.session_id
    gateway.runner._running_agents.clear()
    gateway.runner._running_agents[live.route] = agent
    agent._process_owner_task_ids = {live.route}
    event = gateway.process_event(authority, session.session_id, "watch_match", event_id="scoped-match",
                                  owner_task_id=live.route, pattern="READY", output="READY evidence")
    home = authority.persistence.scope.profile_dir
    from carrier_test_support import enable_ready_results
    from gateway.session_authorities import owner_scope
    with owner_scope(authority):
        enable_ready_results()
    (home / ".env").write_text("WATCH_SCOPE_SECRET=owner-only\n", encoding="utf-8")
    observed = []

    def record_scope(phase):
        from agent.secret_scope import get_secret
        state = current_state()
        assert current_scope().home() == str(home)
        assert get_hermes_home() == home
        assert state.secrets is not None
        assert get_secret("WATCH_SCOPE_SECRET") == "owner-only"
        assert get_terminal_scope() is not None
        # Eligibility and reservation carry the same prepared policy, not a reload under the lock.
        observed.append((phase, state.secrets, state.terminal))

    eligible, reserves = process_inject._eligible, process_inject.boundary_reserves

    def check_eligible(parent):
        record_scope("eligible")
        return eligible(parent)

    def check_reserves(parent, evt, earlier):
        record_scope("reserved")
        assert registry.completion_routing_lock._is_owned()
        return reserves(parent, evt, earlier)

    monkeypatch.setattr(process_inject, "_eligible", check_eligible)
    monkeypatch.setattr(process_inject, "boundary_reserves", check_reserves)
    before = current_state()
    registry.completion_queue.put(event)
    await gateway.runner._drain_watch_notifications(registry.completion_queue)
    assert [phase for phase, _, _ in observed] == ["eligible", "reserved"]
    assert observed[0][1] is observed[1][1] and observed[0][2] is observed[1][2]
    assert current_state() is before
    assert list(registry.completion_queue.queue) == [event]