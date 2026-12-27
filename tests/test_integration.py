"""Unit tests for VSLToolGate: configuration, attaching, and the guardrail
function on its own. tests/test_real_agent.py covers real runs."""

from __future__ import annotations

import warnings

import pytest
from agents import Agent, ToolInputGuardrailData, WebSearchTool, function_tool, handoff, tool_namespace
from agents.exceptions import AgentsException, ToolInputGuardrailTripwireTriggered
from agents.tool_context import ToolContext

from vsl_core.constructs import Fallback, Invariant, PreNode
from vsl_core.exceptions import AutomationDeniedException, InvariantViolation
from vsl_core.metrics import GammaEstimate

from vsl_openai_agents import OpenAIAgentsAdapter, VSLGateDenied, VSLGateError, VSLToolGate, tool_arguments

from .helpers import adapter, cap_gate, headroom_gate


@function_tool
def issue_refund(amount: float) -> str:
    """Issue a refund."""
    return "ok"


@function_tool
def lookup_order(order_id: str) -> str:
    """Look up an order."""
    return "order"


def _data(name: str = "issue_refund", arguments: str = '{"amount": 900}') -> ToolInputGuardrailData:
    context = ToolContext(None, tool_name=name, tool_call_id="call-1", tool_arguments=arguments)
    return ToolInputGuardrailData(context=context, agent=Agent(name="refunds"))


async def _run(gate: VSLToolGate, data: ToolInputGuardrailData | None = None) -> str:
    return (await gate.guardrail.run(data or _data())).behavior["type"]


async def _allow(_candidate) -> None:
    return None


# --- the guardrail function -------------------------------------------------


async def test_passing_gate_allows():
    assert await _run(VSLToolGate({"issue_refund": headroom_gate}), _data(arguments='{"amount": 100}')) == "allow"


async def test_denial_aborts_by_default():
    gate = VSLToolGate({"issue_refund": headroom_gate})
    with pytest.raises(VSLGateDenied) as info:
        await _run(gate)
    denied = info.value
    assert isinstance(denied, (AgentsException, ToolInputGuardrailTripwireTriggered))
    assert isinstance(denied.__cause__, AutomationDeniedException)
    assert denied.denial is denied.original_exception is denied.__cause__
    assert denied.denial.identity_key == "refund-agent"
    assert (denied.tool_name, denied.tool_call_id) == ("issue_refund", "call-1")
    assert denied.guardrail is gate.guardrail
    assert denied.output.behavior["type"] == "raise_exception"
    assert "issue_refund" in str(denied)


async def test_invariant_denial_keeps_its_specific_type():
    with pytest.raises(VSLGateDenied) as info:
        await _run(VSLToolGate({"issue_refund": cap_gate}))
    assert isinstance(info.value.denial, InvariantViolation)
    assert info.value.denial.invariant_name == "refund-cap"


async def test_return_to_model_rejects_without_raising():
    output = await VSLToolGate({"issue_refund": cap_gate}, on_denial="return_to_model").guardrail.run(_data())
    assert output.behavior["type"] == "reject_content"
    assert "refund-cap" in output.behavior["message"]


async def test_unmapped_tools_pass_without_running_gates():
    async def never(_candidate):
        raise AssertionError("must not run")

    assert await _run(VSLToolGate({"issue_refund": never}), _data("lookup_order")) == "allow"


async def test_gates_run_in_order_and_the_first_denial_wins():
    order: list[str] = []

    def recording(name, inner):
        async def gate(candidate):
            order.append(name)
            await inner(candidate)
        return gate

    gates = [recording("first", _allow), recording("cap", cap_gate), recording("budget", headroom_gate)]
    with pytest.raises(VSLGateDenied) as info:
        await _run(VSLToolGate({"issue_refund": gates}))
    assert order == ["first", "cap"]
    assert isinstance(info.value.denial, InvariantViolation)


async def test_accepts_name_gate_pairs_and_custom_candidate_input_fn():
    seen: list = []

    async def gate(candidate):
        seen.append(candidate)

    pairs = [("refund-cap", gate)]
    await _run(VSLToolGate({"issue_refund": pairs}))
    await _run(VSLToolGate({"issue_refund": pairs}, candidate_input_fn=lambda d: d.context.tool_call_id))
    assert seen == [{"amount": 900}, "call-1"]


async def _broken(_candidate):
    raise RuntimeError("monitor down")


async def test_failing_gate_aborts_fail_closed():
    with pytest.raises(VSLGateError) as info:
        await _run(VSLToolGate({"issue_refund": _broken}))
    assert not isinstance(info.value, VSLGateDenied)
    assert isinstance(info.value.__cause__, RuntimeError)


async def test_failing_gate_rejects_in_return_to_model_mode_without_leaking_the_error():
    output = await VSLToolGate({"issue_refund": _broken}, on_denial="return_to_model").guardrail.run(_data())
    assert output.behavior["type"] == "reject_content"
    assert "monitor down" not in output.behavior["message"]


@pytest.mark.parametrize("arguments", ["{not json", "[1, 2]", "null", '"text"'])
async def test_unreadable_arguments_are_fail_closed(arguments):
    with pytest.raises(VSLGateError) as info:
        await _run(VSLToolGate({"issue_refund": _allow}), _data(arguments=arguments))
    assert isinstance(info.value.__cause__, ValueError)


def test_tool_arguments():
    assert tool_arguments(_data(arguments="")) == {}
    assert tool_arguments(_data(arguments='{"amount": 1}')) == {"amount": 1}


@pytest.mark.parametrize("answer", ["false", "yes", 1, 0, None])
async def test_a_rule_that_does_not_answer_true_or_false_stops_the_tool(answer):
    async def rule(_candidate):
        return answer

    gate = adapter.compile_invariant(Invariant(name="i", description="d", rule=rule))
    with pytest.raises(VSLGateError) as info:
        await _run(VSLToolGate({"issue_refund": gate}))
    assert isinstance(info.value.__cause__, TypeError)


# --- attaching ---------------------------------------------------------------


def test_gate_agent_returns_a_gated_copy_and_leaves_the_original_alone():
    gate = VSLToolGate({"issue_refund": cap_gate})
    agent = Agent(name="refunds", instructions="i", tools=[lookup_order, issue_refund])
    gated = gate.gate_agent(agent)
    assert [t.name for t in gated.tools] == ["lookup_order", "issue_refund"]
    assert gated.instructions == "i"
    assert gated.tools[0] is lookup_order
    assert gated.tools[1].tool_input_guardrails == [gate.guardrail]
    assert issue_refund.tool_input_guardrails is None
    assert agent.tools[1] is issue_refund


def test_attaching_twice_runs_the_gate_once_and_other_guardrails_are_kept():
    first, second = VSLToolGate({"issue_refund": cap_gate}), VSLToolGate({"issue_refund": headroom_gate})
    tools = first.gate_tools(first.gate_tools([issue_refund]))
    assert tools[0].tool_input_guardrails == [first.guardrail]
    assert second.gate_tools(tools)[0].tool_input_guardrails == [first.guardrail, second.guardrail]


def test_gate_agent_refuses_a_name_with_no_function_tool():
    gate = VSLToolGate({"isue_refund": cap_gate})
    with pytest.raises(ValueError, match="isue_refund"):
        gate.gate_agent(Agent(name="refunds", tools=[issue_refund]))


def test_gate_agent_refuses_a_handoff():
    billing = Agent(name="billing")
    gate = VSLToolGate({"transfer_to_billing": cap_gate})
    with pytest.raises(ValueError, match="handoffs are not function tools"):
        gate.gate_agent(Agent(name="triage", handoffs=[handoff(billing)]))


def test_hosted_tools_cannot_be_gated():
    search = WebSearchTool()
    with pytest.raises(TypeError, match="WebSearchTool"):
        VSLToolGate({search.name: cap_gate}).gate_tools([search])


async def test_verify_agent_finds_a_forgotten_gate():
    gate = VSLToolGate({"issue_refund": cap_gate})
    agent = Agent(name="refunds", tools=[issue_refund])
    with pytest.raises(ValueError, match="without this gate"):
        await gate.verify_agent(agent)
    with pytest.raises(ValueError, match="no function tool"):
        await gate.verify_agent(Agent(name="refunds", tools=[lookup_order]))
    await gate.verify_agent(gate.gate_agent(agent))


@pytest.mark.parametrize("key", ["issue_refund", "billing.issue_refund"])
def test_namespaced_tools_match_by_plain_or_qualified_name(key):
    gate = VSLToolGate({key: cap_gate})
    tools = tool_namespace(name="billing", description="Billing tools", tools=[issue_refund])
    assert gate.gate_agent(Agent(name="a", tools=tools)).tools[0].tool_input_guardrails == [gate.guardrail]


# --- configuration -----------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs, gates",
    [
        ({"on_denial": "ignore"}, {"refund": _allow}),
        ({}, {}),
        ({}, {"refund": []}),
        ({}, {"refund": ["not-a-gate"]}),
        ({"name": ""}, {"refund": _allow}),
    ],
)
def test_bad_configuration_is_refused(kwargs, gates):
    with pytest.raises((ValueError, TypeError)):
        VSLToolGate(gates, **kwargs)


def test_identity_key_must_be_non_empty():
    with pytest.raises(ValueError):
        OpenAIAgentsAdapter(identity_key="")


async def _sufficient(_candidate) -> GammaEstimate:
    return GammaEstimate(gamma_hat=5.0)


def test_a_fallback_that_asks_for_retries_warns():
    pre_node = PreNode(name="p", description="d", monitor=_sufficient, fallback=Fallback(max_retries=5))
    with pytest.warns(UserWarning, match="does not consume"):
        adapter.compile_pre_node(pre_node)


@pytest.mark.parametrize("fallback", [Fallback(), Fallback(on_failure="AUTOMATION_DENIED", max_retries=0)])
def test_a_fallback_that_denies_at_once_does_not_warn(fallback):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        adapter.compile_pre_node(PreNode(name="p", description="d", monitor=_sufficient, fallback=fallback))
