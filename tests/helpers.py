"""Shared pieces for driving a real Agent through Runner with a scripted model."""

from __future__ import annotations

from typing import Any

from agents import RunConfig, ToolExecutionConfig
from agents.testing import ScriptedModel, assistant_message, function_call

from vsl_core.constructs import Invariant, PreNode
from vsl_core.metrics import GammaEstimate

from vsl_openai_agents import OpenAIAgentsAdapter

REFUND_LIMIT = 500.0
NO_TRACING = RunConfig(tracing_disabled=True)
ONE_AT_A_TIME = RunConfig(
    tracing_disabled=True, tool_execution=ToolExecutionConfig(max_function_tool_concurrency=1)
)


def scripted(*calls: tuple[str, Any], then: str = "done") -> ScriptedModel:
    """A model that asks for every call in one turn, then answers ``then``."""
    turn = [function_call(name, args, call_id=f"call-{i}") for i, (name, args) in enumerate(calls)]
    return ScriptedModel([turn, [assistant_message(then)]])


def tool_outputs(model: ScriptedModel) -> list[str]:
    """What the model was handed back for its tool calls, in its last request."""
    last = model.last_call.input
    return [item["output"] for item in last if isinstance(item, dict) and item.get("type") == "function_call_output"]


async def under_cap(candidate: dict) -> bool:
    return 0 < float(candidate.get("amount", 0.0)) <= REFUND_LIMIT


async def headroom(candidate: dict) -> GammaEstimate:
    amount = float(candidate.get("amount", 0.0))
    return GammaEstimate(gamma_hat=REFUND_LIMIT / amount if amount > 0 else 0.0)


adapter = OpenAIAgentsAdapter(identity_key="refund-agent")
cap_gate = adapter.compile_invariant(Invariant(name="refund-cap", description="d", rule=under_cap))
headroom_gate = adapter.compile_pre_node(
    PreNode(name="refund-within-policy", description="d", monitor=headroom)
)
