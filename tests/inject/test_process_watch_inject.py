"""Watch matches are tool data on a safe local boundary, never extra raw user turns."""
from copy import deepcopy

import pytest

from test_process_completion_inject import _complete, _complete_messages, _messages, _rig
from tests.fixtures.storage_read import transcript_rows


def _watch(registry, ident="proc_watch", *, owner="owner-a", output="READY evidence"):
    from terminal_backends.process_registry import ProcessSession
    session = ProcessSession(id=ident, command=f"run {ident}", owner_task_id=owner,
                             session_key="owner-a", started_at=123, watch_patterns=["READY"],
                             output_buffer=output, notify_on_complete=True)
    registry._running[ident] = session
    registry._check_watch_patterns(session, output)
    return session, registry.completion_queue.queue[-1]


def test_mixed_matches_and_failed_exit_share_one_durable_tool_result(tmp_path, monkeypatch):
    from agent.tool_executor import _flush_session_db_after_tool_progress
    from tools import process_completion_delivery as delivery
    agent, registry = _rig(tmp_path, monkeypatch)
    try:
        process, first = _watch(registry, output="READY first")
        process._watch_cooldown_until = 0
        registry._check_watch_patterns(process, "READY second")
        second = registry.completion_queue.queue[-1]
        registry._finish_exited(process, 7)
        exited = registry.completion_queue.queue[-1]
        messages = _messages()
        assert _flush_session_db_after_tool_progress(agent, messages, stage="partial batch")
        prefix = deepcopy(messages)
        messages.append({"role": "tool", "name": "read_file", "tool_call_id": "call_b", "content": "second"})
        assert _flush_session_db_after_tool_progress(agent, messages, stage="mixed watch batch")
        assert messages[:-1] == prefix
        assert [row["role"] for row in messages] == ["user", "assistant", "tool", "tool"]
        text = messages[-1]["content"]
        assert text.count("READY first") == 2  # one watch match and the failed exit's final output
        assert text.count("READY second") == 1
        assert "exit code 7" in text
        assert text.index("READY second") < text.index("exit code 7")
        assert transcript_rows(agent._session_db, agent.session_id)[-1]["content"] == text
        assert registry.completion_queue.empty()
        assert all(delivery.delivered(registry, e) for e in (first, second, exited))
        # A stale poller snapshot cannot put any of the three identities back on the next result.
        for event in (first, second, exited):
            registry.completion_queue.put(dict(event))
        assert _flush_session_db_after_tool_progress(agent, messages, stage="already persisted")
        assert messages[-1]["content"] == text
    finally:
        agent._session_db.close()


@pytest.mark.parametrize("failure", [False, None, "raise", "budget"])
def test_failed_watch_carrier_returns_whole_run_in_order(tmp_path, monkeypatch, failure):
    from agent.tool_executor import _flush_session_db_after_tool_progress
    from tools import process_completion_delivery as delivery
    from types import SimpleNamespace
    agent, registry = _rig(tmp_path, monkeypatch)
    try:
        _watch(registry)
        _complete(registry, "proc_failure", code=9)
        events = list(registry.completion_queue.queue)
        messages = _complete_messages()
        original = deepcopy(messages)
        if failure == "budget":
            monkeypatch.setattr("agent.tool_executor._budget_for_agent",
                                lambda _: SimpleNamespace(default_result_size=32, turn_budget=64))
        else:
            def fail(*args):
                if failure == "raise":
                    raise OSError("disk full")
                return failure
            monkeypatch.setattr(agent, "_flush_messages_to_session_db", fail)
        assert _flush_session_db_after_tool_progress(agent, messages, stage="watch failure") is (
            failure is None or failure == "budget")
        assert [row["content"] for row in messages if "content" in row] == [
            row["content"] for row in original if "content" in row]
        assert list(registry.completion_queue.queue) == events
        assert all(not delivery.delivered(registry, event) for event in events)
        # Failure released both claims; the ordinary consumer can retry each independently.
        assert all(delivery.claim(registry, event, "fallback") is not None for event in events)
    finally:
        agent._session_db.close()


@pytest.mark.parametrize("barrier", ["heartbeat", "async_delegation", "watch_disabled"])
def test_nonmatch_events_remain_ordering_barriers(tmp_path, monkeypatch, barrier):
    from agent.tool_executor import _flush_session_db_after_tool_progress
    agent, registry = _rig(tmp_path, monkeypatch)
    try:
        _watch(registry, "proc_before")
        middle = {"type": barrier, "owner_task_id": "owner-a", "session_key": "owner-a",
                  "session_id": "barrier", "event_id": "barrier-id"}
        registry.completion_queue.put(middle)
        _watch(registry, "proc_after")
        _complete(registry, "proc_after_exit", code=2)
        messages = _complete_messages()
        assert _flush_session_db_after_tool_progress(agent, messages, stage="watch barrier")
        assert "proc_before" in messages[-1]["content"]
        assert "proc_after" not in messages[-1]["content"]
        assert [event["session_id"] for event in registry.completion_queue.queue] == [
            "barrier", "proc_after", "proc_after_exit"]
    finally:
        agent._session_db.close()


def test_child_match_is_not_adopted_by_conversation_route(tmp_path, monkeypatch):
    from agent.tool_executor import _flush_session_db_after_tool_progress
    agent, registry = _rig(tmp_path, monkeypatch)
    try:
        _watch(registry, "proc_child", owner="sa-child")
        _complete(registry, "proc_owned")
        messages = _complete_messages()
        assert _flush_session_db_after_tool_progress(agent, messages, stage="child watch")
        assert "proc_child" not in messages[-1]["content"]
        assert "OUTPUT proc_owned" in messages[-1]["content"]
        assert [event["session_id"] for event in registry.completion_queue.queue] == ["proc_child"]
    finally:
        agent._session_db.close()


@pytest.mark.parametrize("foreign", ["profile", "pin"])
def test_foreign_watch_stays_on_its_own_fallback_lane(tmp_path, monkeypatch, foreign):
    from agent.tool_executor import _flush_session_db_after_tool_progress
    agent, registry = _rig(tmp_path, monkeypatch)
    try:
        _session, event = _watch(registry)
        if foreign == "profile":
            event["profile_home"] = str(tmp_path / "other-profile")
        else:
            event["parent_session_id"] = "old-session-before-new"
        messages = _complete_messages()
        assert _flush_session_db_after_tool_progress(agent, messages, stage="foreign watch")
        assert messages[-1]["content"] == "second"
        assert list(registry.completion_queue.queue) == [event]
    finally:
        agent._session_db.close()


def test_real_turn_next_request_sees_match_once_without_another_user_row(tmp_path, monkeypatch):
    from tests.agent.test_run_agent import _mock_assistant_msg
    from types import SimpleNamespace
    agent, registry = _rig(tmp_path, monkeypatch)
    del agent._active_turn_id
    agent.compression_enabled = False
    agent.save_trajectories = False
    agent._cached_system_prompt = "FIXED SYSTEM PREFIX"
    requests = []
    tool = SimpleNamespace(id="read", type="function",
                           function=SimpleNamespace(name="read_file", arguments='{"path":"file"}'))
    def response(message, reason):
        return SimpleNamespace(id="response", model="test-model", usage=None,
                               choices=[SimpleNamespace(index=0, message=message, finish_reason=reason)])
    responses = iter([response(_mock_assistant_msg(content="", tool_calls=[tool]), "tool_calls"),
                      response(_mock_assistant_msg(content="Ready; continuing foreground work."), "stop")])
    def create(**kwargs):
        requests.append(deepcopy(kwargs))
        return next(responses)
    agent.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=lambda: None)
    monkeypatch.setattr(agent, "_create_request_openai_client", lambda **kw: agent.client)
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *a, **kw: None)
    monkeypatch.setattr("agent.title_generator.start_title_upgrade", lambda *a, **kw: None)
    def foreground(*args, **kwargs):
        _watch(registry, owner="live-task")
        return "foreground evidence"
    monkeypatch.setattr("tools.calls.handle_function_call", foreground)
    try:
        result = agent.run_conversation("continue work", task_id="live-task")
        assert result["completed"], result
        assert len(requests) == 2
        assert str(requests[-1]["messages"]).count("READY evidence") == 1
        assert requests[0]["messages"][0] == requests[-1]["messages"][0]
        assert [row for row in requests[-1]["messages"] if row["role"] == "user"] == [
            {"role": "user", "content": "continue work"}]
        assert registry.completion_queue.empty()
    finally:
        agent._session_db.close()


@pytest.mark.parametrize("blocked", ["stop", "steer", "budget", "off", "failed_persistence", "human"])
def test_watch_control_priority_preserves_fallback(tmp_path, monkeypatch, blocked):
    from agent.tool_executor import _flush_session_db_after_tool_progress
    from types import SimpleNamespace
    agent, registry = _rig(tmp_path, monkeypatch)
    try:
        _watch(registry)
        attribute, value = {
            "stop": ("_interrupt_requested", True),
            "steer": ("_pending_steer", "human steering"),
            "budget": ("iteration_budget", SimpleNamespace(remaining=0)),
            "off": ("_notification_config", {"display": {"background_process_notifications": "off"}}),
            "failed_persistence": ("_incremental_persistence_failed", True),
            "human": ("_tool_result_carrier_boundary_allowed", lambda: False),
        }[blocked]
        setattr(agent, attribute, value)
        messages = _complete_messages()
        assert _flush_session_db_after_tool_progress(agent, messages, stage="watch control")
        assert messages[-1]["content"] == "second"
        assert registry.completion_queue.qsize() == 1
    finally:
        agent._session_db.close()