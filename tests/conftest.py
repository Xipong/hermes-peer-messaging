"""Make the standalone package discoverable to the shared Hermes test runner."""
from plugin_test_loader import load_plugin

from tests.conftest import (
    _hermetic_environment, _isolate_hermes_home, _live_system_guard,
    _close_leaked_session_dbs, _state_db_write_guard, _checkout_home_guard,
    _ensure_current_event_loop, _reset_tui_gateway_server_state,
    _forbid_real_hermes_home_io, pytest_runtest_protocol,
)
from hermes_cli.plugins import PluginContext

# Only carrier contracts need a host with this optional API.
collect_ignore = [] if hasattr(PluginContext, "register_tool_result_carrier") else ["inject"]

load_plugin()
