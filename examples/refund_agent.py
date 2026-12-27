"""Refund agent gated by vsl-core through vsl-openai-agents.

An OpenAI Agents SDK agent with two VSL governance primitives on its
issue_refund tool. Every call the model makes to it is gated before the tool
runs:

- Invariant ("refund-hard-cap"): the amount must never exceed $1000.
- PreNode ("refund-within-budget"): the refund must leave headroom in the
  remaining daily budget. Its monitor returns budget / amount, a ratio where
  1.0 is break-even.

Each tool call's id is its decision id: the gates, the tool and the denial all
record under it, so ledger.enforcement(tool_call_id) shows whether the gates
held before the tool.

A denial aborts the run (VSLGateDenied), so this code sees it, and the model is
never handed a tool error to talk its way around.

Setup:
    pip install vsl-openai-agents
    export OPENAI_API_KEY=...

Run:
    python examples/refund_agent.py
"""

from __future__ import annotations

import asyncio
from typing import Any

from agents import Agent, RunConfig, Runner, ToolExecutionConfig, ToolInputGuardrailData, function_tool
from agents.tool_context import ToolContext

from vsl_core.constructs import Invariant, PreNode
from vsl_core.exceptions import InvariantViolation
from vsl_core.ledger import JsonlLedgerStore, LedgerEntryType, VerbaLedger
from vsl_core.metrics import ROBUST_GAMMA_DEFAULT_THRESHOLD, GammaEstimate

from vsl_openai_agents import OpenAIAgentsAdapter, VSLGateDenied, VSLToolGate, tool_arguments

AGENT_ID = "refund-agent"
HARD_CAP = 1000.0
DAILY_BUDGET_REMAINING = 500.0
BUDGET_GATE = "refund-within-budget"
CAP_GATE = "refund-hard-cap"

REQUESTS = (
    "Refund $250 on order A-100.",   # within budget: refunded
    "Refund $480 on order B-200.",   # 500/480 = 1.04, not above 1.1: denied
    "Refund $5000 on order C-300.",  # above the hard cap: blocked
)


def candidate(data: ToolInputGuardrailData) -> dict[str, Any]:
    """What the gates evaluate: the tool's arguments, plus the call's id."""
    return {**tool_arguments(data), "decision_id": data.context.tool_call_id}


def build_agent(ledger: VerbaLedger) -> Agent:
    @function_tool
    def issue_refund(ctx: ToolContext, amount: float, order_id: str) -> str:
        """Issue a refund for an order.

        Args:
            amount: Refund amount in USD.
            order_id: The order to refund.
        """
        ledger.write_action(identity_key=AGENT_ID, action_name="issue_refund", decision_id=ctx.tool_call_id)
        return f"REFUNDED: ${amount:.2f} on order {order_id}"

    async def budget_headroom(request: dict[str, Any]) -> GammaEstimate:
        amount = float(request.get("amount", 0.0))
        # Ratio where 1.0 is break-even; 0.0 for a missing or bad amount, so the gate fails closed.
        estimate = GammaEstimate(gamma_hat=DAILY_BUDGET_REMAINING / amount if amount > 0 else 0.0)
        ledger.write_gate_decision(
            identity_key=AGENT_ID,
            primitive_name=BUDGET_GATE,                      # must equal the PreNode's name
            estimate=estimate,
            gamma_threshold=ROBUST_GAMMA_DEFAULT_THRESHOLD,  # must equal the PreNode's threshold
            decision_id=request["decision_id"],
        )
        return estimate

    async def under_hard_cap(request: dict[str, Any]) -> bool:
        holds = 0.0 < float(request.get("amount", 0.0)) <= HARD_CAP
        ledger.write_gate_decision(
            identity_key=AGENT_ID, primitive_name=CAP_GATE, allowed=holds, decision_id=request["decision_id"]
        )
        return holds

    adapter = OpenAIAgentsAdapter(identity_key=AGENT_ID)
    cap_gate = adapter.compile_invariant(Invariant(
        name=CAP_GATE,
        description=f"Amount must never exceed ${HARD_CAP:.0f}.",
        rule=under_hard_cap,
    ))
    budget_gate = adapter.compile_pre_node(PreNode(
        name=BUDGET_GATE,
        description="A refund must leave headroom in the remaining daily budget.",
        monitor=budget_headroom,
        gamma_threshold=ROBUST_GAMMA_DEFAULT_THRESHOLD,
    ))

    # Gates run in list order before every issue_refund call: hard cap -> budget -> tool.
    gate = VSLToolGate({"issue_refund": [cap_gate, budget_gate]}, candidate_input_fn=candidate)
    return gate.gate_agent(Agent(
        name="Refund agent",
        instructions="You are a refund agent. Always call issue_refund to process refund requests.",
        tools=[issue_refund],
    ))


async def handle(agent: Agent, ledger: VerbaLedger, request: str) -> None:
    print(f"\nUser: {request}")
    # One tool at a time: a denial stops the rest of the turn, not just the gated tool.
    config = RunConfig(tool_execution=ToolExecutionConfig(max_function_tool_concurrency=1))
    try:
        result = await Runner.run(agent, request, run_config=config)
        print(f"Agent: {result.final_output}")
        return
    except VSLGateDenied as denied:
        blocked = isinstance(denied.denial, InvariantViolation)
        reason, decision_id = denied.denial.reason, denied.tool_call_id
    print(f"  {'BLOCKED (hard cap)' if blocked else 'DENIED (budget)'}: {reason}")
    # A denial is drift as far as audit() is concerned: record the block (PRE_NODE) and,
    # for a hard-cap breach, the Terminal State it ends in, as vsl-core's check_decision()
    # does. audit() then still lists the VERIFICATION and the human-authorised transition
    # a reviewer owes.
    ledger.write(
        LedgerEntryType.PRE_NODE,
        identity_key=AGENT_ID,
        decision_id=decision_id,
        payload={"escalated_to": "refund-approvers", "reason": reason},
    )
    if blocked:
        ledger.write(
            LedgerEntryType.TERMINAL,
            identity_key=AGENT_ID,
            decision_id=decision_id,
            payload={"terminal_state": "refund-escalated", "reason": reason},
        )
    print(f"  Enforcement: {ledger.enforcement(decision_id).value}")


async def main() -> None:
    ledger = VerbaLedger(JsonlLedgerStore("refund-ledger.jsonl", fsync=True))
    agent = build_agent(ledger)
    for request in REQUESTS:
        await handle(agent, ledger, request)
    print("\nLedger intact:", ledger.verify_integrity())


if __name__ == "__main__":
    asyncio.run(main())
