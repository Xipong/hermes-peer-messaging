"""Prefer the public storage APIs, retaining mail support on pre-#123218 hosts."""
from contextlib import ExitStack, contextmanager
from inspect import signature

from hermes_cli.active_sessions import active_session_registry_snapshot

try:
    from plugins.plugin_storage import file_lock
except ImportError:
    from hermes_cli.active_sessions import _FileLock

    @contextmanager
    def file_lock(path, *, timeout=None):
        with ExitStack() as stack:
            try:
                stack.enter_context(_FileLock(path, timeout=timeout))
            except RuntimeError as exc:
                if isinstance(exc.__cause__, BlockingIOError):
                    raise TimeoutError(str(exc)) from exc
                raise
            yield


_READ_ONLY = "read_only" in signature(active_session_registry_snapshot).parameters


def live_entries(home):
    if _READ_ONLY:
        return active_session_registry_snapshot(home, read_only=True)
    from hermes_cli.active_sessions import _prune_dead, _read_entries, _state_path
    return _prune_dead(_read_entries(_state_path(home), strict=True))
