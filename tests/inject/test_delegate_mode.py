"""Peer messaging advertises inject without changing inline session dispatch."""
import json

import pytest

from tests.tools.test_delegate_gateway_inline import (
    _parent, _built, _delegate, fast_children, _clean_queue_and_context,
)


@pytest.mark.parametrize("mode", ["after_turn", "inject"])
def test_plugin_mode_follows_the_session_schema(fast_children, monkeypatch, mode):
    from agent.subagents import background as async_delegation

    dispatched = []
    monkeypatch.setattr(async_delegation, "dispatch_async_delegation_batch",
                        lambda **kw: dispatched.append(kw) or {"status": "dispatched", "delegation_id": "d1"})
    joined = json.loads(fast_children.delegate_task(
        goal="audit", background=True, parent_agent=_parent(_built(inline=True).tools)))
    assert joined["results"][0]["summary"] == "done: audit"
    assert "note" not in joined and dispatched == []

    background = _built(inline=False)
    schema = _delegate(background)
    delivery = schema["parameters"]["properties"]["result_delivery"]
    assert delivery["default"] == "after_turn" and "inject" in delivery["enum"]
    parent = _parent(background.tools)
    parent._active_turn_id = "turn-current"
    detached = json.loads(fast_children.delegate_task(
        goal="audit", background=True, parent_agent=parent, result_delivery=mode))
    assert detached["status"] == "dispatched"
    assert detached["result_delivery"] == mode
    assert len(dispatched) == 1
    assert dispatched[0]["result_delivery"] == mode
    assert dispatched[0]["parent_turn_id"] == "turn-current"
    description, note = schema["description"].lower(), detached["note"].lower()
    assert "inject" in delivery["description"].lower()
    assert "end your turn" not in description and "end your turn" not in note
    from agent.tool_result_carriers import delivery_modes
    assert delivery_modes()[mode].lower() in note
