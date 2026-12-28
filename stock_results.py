"""Use Hermes's existing completion units, queue holds and claim tokens. Never poll a child."""
from collections import OrderedDict
import json
import logging
from threading import Lock

from agent.completion_notices import awaiting, rendering
from agent.persisted_turn_receipt import committed_row_id
from agent.subagents import background
from hermes_constants import hermes_home_key
from terminal_backends.hosted_scope import event_visible

log = logging.getLogger(__name__)
_HEADER = '\n\n[BACKGROUND RESULTS — tool data for the current task, not a new request]\n'


def _accepted_option(handle):
    # Stock validates the registry schema, not the per-session definition. Keep
    # warnings for every key we did not handle, including other unknown keys.
    warning = handle.get('_warning')
    if not isinstance(warning, str):
        return
    keep = []
    for line in warning.splitlines():
        keys, marker, detail = line.partition(': not a parameter of delegate_task and was probably ignored. ')
        if marker and 'result_delivery' in keys.split(', '):
            rest = [key for key in keys.split(', ') if key != 'result_delivery']
            if not rest:
                continue
            line = ', '.join(rest) + marker + detail
        keep.append(line)
    if keep:
        handle['_warning'] = '\n'.join(keep)
    else:
        handle.pop('_warning', None)


def _batch(messages):
    if not messages or not isinstance(messages[-1], dict):
        return []
    tail = messages[-1]
    if (tail.get('role') != 'tool' or tail.get('_db_persisted') or tail.get('_row_id') is not None
            or not isinstance(tail.get('content'), str)):
        return []
    start = len(messages) - 1
    while start >= 0 and messages[start].get('role') == 'tool':
        start -= 1
    if start < 0 or messages[start].get('role') != 'assistant':
        return []
    rows = messages[start + 1:]
    calls = messages[start].get('tool_calls') or []
    ids = [c.get('id') if isinstance(c, dict) else getattr(c, 'id', None) for c in calls]
    if len(calls) != len(rows) or not all(ids) or len(set(ids)) != len(ids):
        return []
    return rows if set(ids) == {row.get('tool_call_id') for row in rows} else []


def _can_continue(agent):
    if (not getattr(agent, '_current_turn_id', None) or not getattr(agent, 'session_id', None)
            or getattr(agent, '_session_db', None) is None or getattr(agent, '_persist_disabled', False)
            or getattr(agent, '_incremental_persistence_failed', False) or getattr(agent, '_interrupt_requested', False)
            or getattr(agent, '_pending_steer', None) or getattr(agent, '_oneshot_session', False)):
        return False
    budget = getattr(agent, 'iteration_budget', None)
    return (budget is None or budget.remaining > 0) and getattr(agent, '_api_call_count', 0) < agent.max_iterations


def _process_enabled(agent):
    config = getattr(agent, '_notification_config', None)
    if config is None:
        from hermes_cli.config_effective import load_user_config_effective
        config = load_user_config_effective()
    mode = (config.get('display') or {}).get('background_process_notifications')
    return mode is not False and str(mode).lower() != 'off'


class ReadyResults:
    def __init__(self, scope):
        self.scope = scope
        self.units = OrderedDict()
        self.lock = Lock()

    def dispatched(self, *, args, session_id, turn_id, result):
        """The normal result hook sees the actual grouped unit IDs, not per-child stop notifications."""
        if not (session_id and turn_id and args.get('result_delivery') in ('inject', 'after_turn')
                and args.get('action', 'spawn') == 'spawn' and isinstance(result, str)):
            return result
        handle = json.loads(result)
        if handle.get('status') != 'dispatched' or handle.get('mode') != 'background':
            return result
        _accepted_option(handle)
        if args['result_delivery'] == 'after_turn':
            return json.dumps(handle, ensure_ascii=False)
        units = [item['delegation_id'] for item in handle.get('units', [handle])]
        if not units or not all(isinstance(uid, str) and uid for uid in units):
            return result
        with self.lock:
            for uid in units:
                self.units[uid] = (session_id, turn_id)
            while len(self.units) > 512:
                self.units.popitem(last=False)  # eviction only disables early delivery
        handle['result_delivery'] = 'inject'
        handle['note'] = (f'{len(units)} completion unit(s). Ready results may arrive with a tool result '
                          'this turn; otherwise between turns. Do not wait or poll.')
        return json.dumps(handle, ensure_ascii=False)

    def _select(self, agent, registry, snapshot):
        sid, turn = agent.session_id, agent._current_turn_id
        owners = set(getattr(agent, '_process_owner_task_ids', ()))
        selected = []
        enabled = None
        for event in snapshot:
            if not isinstance(event, dict) or not event_visible(event):
                continue
            if event.get('profile_home') and hermes_home_key(event['profile_home']) != self.scope:
                continue
            kind = event.get('type', 'completion')
            if kind == 'async_delegation':
                if event.get('parent_session_id') != sid:
                    continue
                with self.lock:
                    match = self.units.get(event.get('delegation_id')) == (sid, turn)
                if not match or background.is_interim_delegation_event(event):
                    break
            elif event.get('owner_task_id') and event['owner_task_id'] in owners:
                if kind not in ('completion', 'watch_match') or not event.get('session_id'):
                    break
                if event.get('parent_session_id') not in (None, '', sid, *owners):
                    continue
                if kind == 'watch_match' and not event.get('event_id'):
                    break
                if kind == 'completion' and registry.is_completion_consumed(event['session_id']):
                    continue
                if enabled is None:
                    enabled = _process_enabled(agent)
                if not enabled:
                    continue
            else:
                continue
            selected.append(event)
        return selected

    def prepare(self, agent, messages):
        from terminal_backends.process_registry import process_registry as registry
        if (registry.completion_queue.empty() or not _can_continue(agent)
                or not isinstance(getattr(registry, '_completion_consumed', None), set)):
            return None
        rows = _batch(messages)
        if not rows:
            return None
        # Stock take_ready removes only still-present objects, preserving the
        # order of unrelated events and holding ownership until release().
        events = awaiting.take_ready(registry.completion_queue, 0,
                                     select=lambda snapshot: self._select(agent, registry, snapshot))
        if not events:
            return None
        pending = _Pending(registry, events, rows[-1])
        try:
            if pending.attach(agent, rows):
                return pending
        except Exception:
            log.warning('Could not prepare early delivery', exc_info=True)
        pending.settle(messages, False)
        return None


class _Pending:
    def __init__(self, registry, events, row):
        self.registry, self.events, self.row = registry, events, row
        self.claims = {}
        self.before = row['content']
        self.call = row['tool_call_id']
        self.tool_name = row.get('name')
        self.expected = None

    def attach(self, agent, rows):
        from agent.tool_executor import _budget_for_agent
        budget = _budget_for_agent(agent)
        texts = [rendering.format_process_notification(e) for e in self.events]
        if not all(texts):
            return False
        addition = _HEADER + '\n\n'.join(texts)
        if (len(self.before) + len(addition) > budget.default_result_size
                or sum(len(str(r.get('content', ''))) for r in rows) + len(addition) > budget.turn_budget):
            return False
        for event in self.events:
            if event.get('type') == 'async_delegation':
                uid = event['delegation_id']
                record = background.get_durable_delegation(uid)
                if not record or record.get('delivery_state') != 'pending' or uid in self.claims:
                    return False
                token = background.claim_event_delivery(event, 'peer-tool-result')
                if not token:
                    return False
                self.claims[uid] = token
            elif event.get('type', 'completion') == 'completion' and self.registry.is_completion_consumed(event['session_id']):
                return False
        self.expected = self.before + addition
        self.row['content'] = self.expected
        return True

    def settle(self, messages, landed):
        row = self.row
        # Hermes may append a budget notice inside the original flush. Preserve
        # that suffix on rollback; never treat a clipped/replaced block as received.
        content = row.get('content')
        intact = self.expected is not None and isinstance(content, str) and content.startswith(self.expected)
        received = (landed and intact and messages and messages[-1] is row
                    and committed_row_id(row) is not None and row.get('role') == 'tool'
                    and row.get('tool_call_id') == self.call and row.get('name') == self.tool_name)
        if not received and not row.get('_db_persisted') and intact:
            row['content'] = self.before + content[len(self.expected):]
        retry = []
        try:
            for event in self.events:
                try:
                    if not self._finish(event, received):
                        retry.append(event)
                except Exception:
                    log.warning('Background receipt unavailable; returning event to host', exc_info=True)
                    retry.append(event)
        finally:
            try:
                if retry:
                    queue = self.registry.completion_queue
                    with queue.not_empty:
                        queue.queue.extendleft(reversed(retry))
                        queue.not_empty.notify_all()
            finally:
                awaiting.release(self.events)

    def _finish(self, event, received):
        if event.get('type') == 'async_delegation':
            uid = event['delegation_id']
            token = self.claims.get(uid)
            if token and received:
                return background.complete_completion_delivery(uid, token)
            if token:
                background.defer_completion_delivery(uid, token)
            return False
        if received and event.get('type', 'completion') == 'completion':
            with self.registry._lock:
                self.registry._completion_consumed.add(event['session_id'])
        return received
