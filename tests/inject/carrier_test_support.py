"""Register the native carrier API in the current test-owned profile."""
from importlib import import_module

from hermes_cli.plugins import PluginContext, PluginManifest, discover_plugins, get_plugin_manager

_handles = []


def enable_ready_results():
    # Discovery clears prior registrations; finish it before adding this test-owned carrier.
    discover_plugins()
    manager = get_plugin_manager()
    if any(owner is manager and handle.active for owner, handle in _handles):
        return
    carrier = import_module("peer-messaging.carriers").ReadyResultsCarrier()
    context = PluginContext(PluginManifest("peer-carrier-test"), manager)
    handle = context.register_tool_result_carrier(carrier)
    _handles.append((manager, handle))


def release_ready_results():
    for _manager, handle in reversed(_handles):
        handle.dispose()
    _handles.clear()
