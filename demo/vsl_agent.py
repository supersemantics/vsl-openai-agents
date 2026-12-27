"""WITH VSL: the same agents, with gates on update_seat and a Verba Ledger.

The tools, prompts, handoffs and model stay as upstream wrote them.
"""

from __future__ import annotations

from types import ModuleType
from typing import Any

from agents import Agent, RunContextWrapper, RunHooks, Tool, ToolInputGuardrailData

from vsl_core.constructs import Invariant
from vsl_core.ledger import LedgerEntryType, VerbaLedger

from original_agent import load_airline
from policy import SEAT_RULES
from vsl_openai_agents import OpenAIAgentsAdapter, VSLGateDenied, VSLToolGate, tool_arguments

AGENT_ID = "seat-booking-agent"


def candidate(data: ToolInputGuardrailData) -> dict[str, Any]:
    """What the gates judge: the model's arguments, plus who is signed in. That
    comes from the app's run context, so the model can't make it up."""
    return {
        **tool_arguments(data),
        "signed_in_as": data.context.context.passenger_name,
        "decision_id": data.context.tool_call_id,
    }


def seat_gates(ledger: VerbaLedger) -> list:
    """One Invariant per seat rule, each recording its decision and the reason."""
    adapter = OpenAIAgentsAdapter(identity_key=AGENT_ID)

    def compile_rule(check):
        name = check.__name__.replace("_", "-")

        async def rule(request: dict[str, Any]) -> bool:
            holds, detail = check(request)
            ledger.write_gate_decision(
                identity_key=AGENT_ID, primitive_name=name, allowed=holds,
                decision_id=request["decision_id"], extra_payload={"detail": detail},
            )
            return holds

        return adapter.compile_invariant(Invariant(name=name, description=check.__doc__, rule=rule))

    return [compile_rule(check) for check in SEAT_RULES]


class RecordActions(RunHooks):
    """Records each seat change that ran, so the ledger can show its gates came first."""

    def __init__(self, ledger: VerbaLedger):
        self.ledger = ledger

    async def on_tool_end(self, context: RunContextWrapper, agent: Agent, tool: Tool, result: Any) -> None:
        if tool.name == "update_seat":
            self.ledger.write_action(
                identity_key=AGENT_ID, action_name=tool.name, decision_id=context.tool_call_id
            )


async def load_gated_airline(ledger: VerbaLedger) -> ModuleType:
    airline = load_airline()
    gate = VSLToolGate({"update_seat": seat_gates(ledger)}, candidate_input_fn=candidate)
    # Changed in place, because the triage agent's handoff already points at this agent.
    seat_agent = airline.seat_booking_agent
    seat_agent.tools = gate.gate_tools(seat_agent.tools)
    await gate.verify_agent(seat_agent)
    return airline


def record_denial(ledger: VerbaLedger, denied: VSLGateDenied) -> str:
    """Record the block and who now owns it. Returns the reason the rule gave."""
    detail = [
        entry.payload["detail"] for entry in ledger.store.all_entries()
        if entry.decision_id == denied.tool_call_id and "detail" in entry.payload
    ][-1]
    ledger.write(
        LedgerEntryType.PRE_NODE, identity_key=AGENT_ID, decision_id=denied.tool_call_id,
        payload={"escalated_to": "airline-staff", "reason": denied.denial.reason},
    )
    ledger.write(
        LedgerEntryType.TERMINAL, identity_key=AGENT_ID, decision_id=denied.tool_call_id,
        payload={"terminal_state": "transferred-to-staff", "reason": denied.denial.reason},
    )
    return detail
