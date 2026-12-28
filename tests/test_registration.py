"""Exercise the installed plugin entry point with and without carrier support."""
from importlib import import_module
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hermes_cli.plugins import PluginContext


def _register(**capabilities):
    ctx = SimpleNamespace(register_tool=Mock(), register_hook=Mock(), **capabilities)
    import_module("peer-messaging").register(ctx)
    tools = {call.kwargs["name"] for call in ctx.register_tool.call_args_list}
    hooks = {call.args[0] for call in ctx.register_hook.call_args_list}
    assert {"peer_sessions", "peer_send", "peer_receive"} <= tools
    assert {"pre_llm_call", "transform_tool_result", "pre_api_request",
            "post_api_request", "api_request_error"} <= hooks


def test_mail_registration_does_not_require_a_carrier(monkeypatch):
    monkeypatch.setitem(sys.modules, "peer-messaging.carriers", None)
    _register()


@pytest.mark.skipif(not hasattr(PluginContext, "register_tool_result_carrier"),
                    reason="This Hermes checkout only supports mail")
def test_native_registration_adds_inject_and_disposal_restores_stock_modes():
    from agent.tool_result_carriers import delivery_modes
    from hermes_cli.plugins import PluginManifest, discover_plugins, get_plugin_manager

    discover_plugins()
    context = PluginContext(PluginManifest("peer-messaging"), get_plugin_manager())
    before = delivery_modes()
    assert "inject" not in before
    handle = None

    def register_carrier(provider):
        nonlocal handle
        handle = context.register_tool_result_carrier(provider)

    try:
        _register(register_tool_result_carrier=register_carrier)
        assert handle is not None and handle.active
        assert delivery_modes()["inject"]
        assert delivery_modes()["after_turn"] == before["after_turn"]
    finally:
        if handle is not None:
            handle.dispose()
    assert delivery_modes() == before
