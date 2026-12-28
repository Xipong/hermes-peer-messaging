"""Two reversible, in-process adapters for stock Hermes without the native carrier API."""
from functools import wraps
from hashlib import sha256
import inspect
import logging
import os
from threading import RLock

log = logging.getLogger(__name__)
# Source fingerprints, not a version comparison: a backport or another wrapper must
# not be mistaken for the tested call sites. Reviewed on Hermes 8f3e7469835.
_SURFACE = 'agent_tool_surface'
_FLUSH = '_flush_session_db_after_tool_progress'
_PINS = {_SURFACE: '33b78c236e1cf86c394a', _FLUSH: '7e6734725e87d4a28ca7'}
_TAG = '_peer_messaging_stock_v1'


def _known(module, name):
    return _matches_original(module, name, getattr(module, name, None))


def _matches_original(module, name, fn):
    if (not inspect.isfunction(fn) or fn.__module__ != module.__name__ or fn.__name__ != name
            or hasattr(fn, '__wrapped__') or fn.__code__.co_name != name):
        return False
    source = inspect.getsource(fn).strip().encode()
    return sha256(source).hexdigest()[:20] == _PINS[name]


def _schema(tools):
    from tools import delegate_task_tool as delegate
    for i, tool in enumerate(tools):
        fn = tool.get('function', {})
        if fn.get('name') != 'delegate_task':
            continue
        params = fn['parameters']
        props = params['properties']
        if 'action' not in props or 'result_delivery' in props:
            break  # joined/one-shot, or already supplied by another implementation
        text = fn['description']
        for grouping in (delegate._DELIVERY_JOINED, delegate._DELIVERY_INDEPENDENT):
            old = delegate._DESCRIPTION_DELIVERY.format(delivery=grouping)
            if old not in text:
                continue
            new = (f'Background dispatch returns transcript paths; results arrive when children finish{grouping}. '
                   'Continue independent work. Never wait or poll for a child.\n\n')
            option = {'type': 'string', 'enum': ['after_turn', 'inject'], 'default': 'after_turn',
                      'description': 'after_turn: between turns. inject: a ready group may ride a fresh tool result '
                                     'this turn; otherwise normal delivery. No extra request.'}
            updated = {**params, 'properties': {**props, 'result_delivery': option}}
            result = list(tools)
            result[i] = {**tool, 'function': {**fn, 'description': text.replace(old, new), 'parameters': updated}}
            return result
    return tools


class _Bridge:
    def __init__(self, toolsets, executor):
        self.owners = {}
        surface = getattr(toolsets, _SURFACE)
        flush = getattr(executor, _FLUSH)

        @wraps(surface)
        def build(agent, tools):
            result = surface(agent, tools)
            try:
                if self.current(agent) is not None:
                    return _schema(result)
            except Exception:
                log.debug('Keeping stock delegation schema', exc_info=True)
            return result

        @wraps(flush)
        def persist(agent, messages, *, stage, ahead=()):
            prepared = None
            try:
                if not ahead and stage.startswith('tool result '):
                    owner = self.current(agent)
                    if owner is not None:
                        prepared = owner.prepare(agent, messages)
            except Exception:
                log.warning('Keeping ordinary background delivery', exc_info=True)
            landed = False
            try:
                landed = flush(agent, messages, stage=stage, ahead=ahead)
                return landed
            finally:
                if prepared is not None:
                    try:
                        prepared.settle(messages, landed is True)
                    except Exception:
                        log.exception('Could not settle background results')

        self.slots = ((toolsets, _SURFACE, surface, build), (executor, _FLUSH, flush, persist))
        for _, _, _, wrapper in self.slots:
            setattr(wrapper, _TAG, self)

    def attached(self):
        return all(getattr(module, key, None) is wrapper for module, key, _, wrapper in self.slots)

    def current(self, agent):
        if (not self.owners or not self.attached() or getattr(agent, '_delegate_depth', 0)
                or getattr(agent, 'platform', None) not in ('cli', 'tui', 'desktop')):
            return None
        from hermes_constants import hermes_home_key
        return self.owners.get(hermes_home_key())

    def detach(self):
        for module, key, original, wrapper in self.slots:
            if getattr(module, key, None) is wrapper:
                setattr(module, key, original)


def install(ctx):
    """Share wrappers across profile imports. Unload only what this registration owns."""
    if os.getenv('HERMES_PEER_STOCK_BRIDGE') == '0':
        return None
    try:
        from hermes_cli.plugins import PluginContext
        if not isinstance(ctx, PluginContext) or hasattr(ctx, 'register_tool_result_carrier'):
            return None
        if ctx.get_config('stock_bridge', True) is not True:
            return None
        from hermes_constants import hermes_home_key
        from agent import tool_executor
        from tools import toolsets
        from .stock_results import ReadyResults
        scope = ctx._manager.scope_key
        if scope != hermes_home_key() or not callable(getattr(tool_executor, '_budget_for_agent', None)):
            return None
        # Different profiles load distinct copies of this plugin. Use one lock even
        # on simultaneous first discovery; don't keep plugin instances on the host.
        lock = vars(toolsets).setdefault('_peer_messaging_install_lock', RLock())
        with lock:
            bridge = getattr(getattr(toolsets, _SURFACE, None), _TAG, None)
            if bridge is None:
                if not (_known(toolsets, _SURFACE) and _known(tool_executor, _FLUSH)):
                    log.info('Unknown Hermes tool boundary; keeping after-turn delivery')
                    return None
                bridge = _Bridge(toolsets, tool_executor)
            elif not bridge.attached() or any(not _matches_original(module, key, original)
                                               for module, key, original, _ in bridge.slots):
                return None
            owner = ReadyResults(scope)

            def unload():
                with lock:
                    if bridge.owners.get(scope) is owner:
                        del bridge.owners[scope]
                    if not bridge.owners:
                        bridge.detach()

            handle = ctx.on_unload(unload)
            if not handle.active:
                return None
            try:
                if not bridge.owners:
                    for module, key, original, wrapper in bridge.slots:
                        if getattr(module, key) is not original:
                            raise RuntimeError('Tool boundary changed during setup')
                        setattr(module, key, wrapper)
                bridge.owners[scope] = owner
                return owner
            except Exception:
                unload()
                raise
    except Exception:
        log.warning('Stock bridge unavailable; mail remains enabled', exc_info=True)
        return None
