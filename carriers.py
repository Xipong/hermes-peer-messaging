"""Peer messaging's native tool-result carrier for ready background evidence."""
from __future__ import annotations

from agent.tool_result_carriers import ToolResultCarrierProvider, background_events as host

from . import delegation_inject as delegation, process_inject as process

_STATE = "_peer_ready_results_carrier_state"


def _empty_process_state():
    return {"target": None, "original": None, "events": [], "claims": []}


class ReadyResultsCarrier(ToolResultCarrierProvider):
    @property
    def name(self):
        return "peer-ready-results"

    delivery_modes = {
        "inject": "An already-ready completion may ride the final new tool result of a complete batch "
                  "in this parent turn. Never waits or adds a request; a missed boundary falls back "
                  "to ordinary after-turn delivery. Grouped tasks still finish together.",
    }

    def prepare(self, agent, messages, *, storage_env=None, budget_config=None):
        state = {"batch_size": 0, "process": _empty_process_state()}
        setattr(agent, _STATE, state)
        try:
            state["batch_size"] = delegation.prepare_tool_boundary_inject(
                agent, messages, storage_env=storage_env, budget_config=budget_config)
            try:
                process._prepare_carrier(agent, messages, host.process_registry, state["process"],
                                         budget_config, state["batch_size"])
            except Exception:
                process.logger.warning("Process carrier preparation failed; retaining fallback", exc_info=True)
                self._settle_process(state)
            return state
        except Exception:
            self.release(agent, messages, turn_id=str(getattr(agent, "_active_turn_id", "") or ""))
            raise

    @staticmethod
    def _settle_process(state):
        pending = state.get("process")
        if pending is not None:
            process._settle_carrier(host.process_registry, pending)
            state["process"] = None  # conflict rollback and normal settlement can share an operation

    def settle(self, agent, messages, state, *, flush_result):
        self._settle_process(state)
        delegation.settle_tool_boundary_inject(
            agent, messages, completed_batch_size=state["batch_size"], flush_result=flush_result)
        if getattr(agent, _STATE, None) is state:
            delattr(agent, _STATE)

    def release(self, agent, messages, *, turn_id):
        state = getattr(agent, _STATE, None)
        if state is not None:
            self._settle_process(state)
        delegation.release_pending_injects_safely(agent, messages, turn_id=turn_id)

    def row_fields(self, agent, message):
        event_ids = message.get("_delegation_event_ids")
        if not event_ids:
            return {}
        return {"_delegation_delivery_claims": {
            entry["event_id"]: entry["claim_id"]
            for entry in getattr(agent, delegation._PENDING_CLAIMS_ATTR, ())
            if entry.get("message") is message and entry.get("event_id") in event_ids
        }}

    def prepare_reservation(self, agent, event):
        if (event.get("type") == "async_delegation"
                and str(event.get("result_delivery") or "after_turn").strip().lower() == "inject"):
            # Recognize older hints too: a False predicate lets the idle routing
            # consumer use its existing fallback while another turn is running.
            return lambda earlier: delegation._eligible_inject_event(
                event, str(getattr(agent, "_active_turn_id", "") or ""))
        if event.get("type", "completion") in {"completion", "watch_match"} and process._eligible(agent):
            return lambda earlier: process.boundary_reserves(agent, event, earlier)
        return None
