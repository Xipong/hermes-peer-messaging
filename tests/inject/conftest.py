"""Keep migrated runtime contracts under Hermes's own hermetic guards."""
import pytest

from tests.agent.conftest import _fast_retry_backoff
from carrier_test_support import enable_ready_results, release_ready_results


@pytest.fixture(autouse=True)
def ready_results(_hermetic_environment):
    enable_ready_results()
    try:
        yield
    finally:
        release_ready_results()
