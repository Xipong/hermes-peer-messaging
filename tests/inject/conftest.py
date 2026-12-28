"""Keep migrated runtime contracts under Hermes's own hermetic guards."""
import pytest

from hermes_cli.plugins import PluginContext
from tests.agent.conftest import _fast_retry_backoff
from carrier_test_support import enable_ready_results, release_ready_results


@pytest.fixture(autouse=True)
def ready_results(_hermetic_environment):
    # Hermes's parallel runner passes each file explicitly, bypassing collect_ignore.
    if not hasattr(PluginContext, 'register_tool_result_carrier'):
        pytest.skip('Native carrier contract; stock Hermes uses tests/test_stock_*.py')
    enable_ready_results()
    try:
        yield
    finally:
        release_ready_results()
