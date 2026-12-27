"""End to end through the SDK's own Runner, no API key: a scripted model asks
for tool calls, and the tests check what the tool, the model and the caller
each see. Some tests pin SDK behaviour the README relies on."""

from __future__ import annotations

import asyncio

import pytest
from agents import (
    Agent,
    RunConfig,
    Runner,
    SQLiteSession,
    ToolExecutionConfig,
    ToolInputGuardrailTripwireTriggered,
    function_tool,
    handoff,
    tool_namespace,
)
from agents.testing import ScriptedModel, assistant_message, function_call
from agents.tool_context import ToolContext

from vsl_core.constructs import PreNode
from vsl_core.exceptions import InvariantViolation
from vsl_core.ledger import Enforcement, VerbaLedger
from vsl_core.metrics import ROBUST_GAMMA_DEFAULT_THRESHOLD, GammaEstimate

from vsl_openai_agents import OpenAIAgentsAdapter, VSLGateDenied, VSLGateError, VSLToolGate, tool_arguments

from .helpers import NO_TRACING, ONE_AT_A_TIME, REFUND_LIMIT, cap_gate, headroom_gate, scripted, tool_outputs


def _setup(amount, *, on_denial="abort", gates=headroom_gate, **tool_options):
    executed: list[float] = []

    @function_tool(**tool_options)
    def issue_refund(amount: float) -> str:
        """Issue a refund."""
        executed.append(amount)
        return f"REFUNDED {amount}"

    model = scripted(("issue_refund", {"amount": amount}))
    gate = VSLToolGate({"issue_refund": gates}, on_denial=on_denial)
    return gate.gate_agent(Agent(name="refunds", model=model, tools=[issue_refund])), model, executed


async def test_allowed_call_runs_the_tool():
    agent, model, executed = _setup(100.0)
    result = await Runner.run(agent, "refund", run_config=NO_TRACING)
    assert executed == [100.0]
    assert result.final_output == "done"
    assert tool_outputs(model) == ["REFUNDED 100.0"]


async def test_denied_call_aborts_the_run_and_never_runs_the_tool():
    agent, model, executed = _setup(900.0)
    with pytest.raises(VSLGateDenied) as info:
        await Runner.run(agent, "refund", run_config=NO_TRACING)
    assert executed == []
    assert len(model.calls) == 1  # the model was never handed a result to carry on from
    assert info.value.tool_name == "issue_refund"
    assert info.value.tool_call_id == "call-0"


def test_denied_call_aborts_run_sync_too():
    agent, _, executed = _setup(900.0)
    with pytest.raises(VSLGateDenied):
        Runner.run_sync(agent, "refund", run_config=NO_TRACING)
    assert executed == []


async def test_denied_call_aborts_a_streamed_run_too():
    agent, _, executed = _setup(900.0)
    result = Runner.run_streamed(agent, "refund", run_config=NO_TRACING)
    with pytest.raises(VSLGateDenied):
        async for _event in result.stream_events():
            pass
    assert executed == []


async def test_existing_tripwire_handlers_catch_a_denial():
    agent, _, _ = _setup(900.0)
    with pytest.raises(ToolInputGuardrailTripwireTriggered):
        await Runner.run(agent, "refund", run_config=NO_TRACING)


async def test_invariant_denial_reaches_the_caller_as_its_specific_type():
    agent, _, executed = _setup(5000.0, gates=[cap_gate, headroom_gate])
    with pytest.raises(VSLGateDenied) as info:
        await Runner.run(agent, "refund", run_config=NO_TRACING)
    assert isinstance(info.value.denial, InvariantViolation)
    assert executed == []


async def test_return_to_model_tells_the_model_and_the_run_continues():
    agent, model, executed = _setup(900.0, on_denial="return_to_model")
    result = await Runner.run(agent, "refund", run_config=NO_TRACING)
    assert executed == []
    assert result.final_output == "done"
    assert "DENIED" in tool_outputs(model)[0] and "refund-within-policy" in tool_outputs(model)[0]
    assert [r.output.behavior["type"] for r in result.tool_input_guardrail_results] == ["reject_content"]


async def test_gate_failure_aborts_the_run():
    async def broken(_candidate):
        raise RuntimeError("monitor down")

    agent, _, executed = _setup(100.0, gates=broken)
    with pytest.raises(VSLGateError) as info:
        await Runner.run(agent, "refund", run_config=NO_TRACING)
    assert not isinstance(info.value, VSLGateDenied)
    assert executed == []


async def test_malformed_arguments_stop_at_the_gate():
    agent, model, executed = _setup(1.0)
    model = ScriptedModel([[function_call("issue_refund", "{oops", call_id="c")], [assistant_message("done")]])
    with pytest.raises(VSLGateError):
        await Runner.run(agent.clone(model=model), "refund", run_config=NO_TRACING)
    assert executed == []


async def test_a_session_after_an_abort():
    """What the session holds after an abort decides whether the next turn works:
    the API rejects a function call that has no output."""
    agent, _, executed = _setup(900.0)
    session = SQLiteSession("s")
    with pytest.raises(VSLGateDenied):
        await Runner.run(agent, "refund", session=session, run_config=NO_TRACING)
    model = ScriptedModel([[assistant_message("hello")]])
    result = await Runner.run(agent.clone(model=model), "next", session=session, run_config=NO_TRACING)
    assert result.final_output == "hello"
    sent = model.last_call.input
    calls = {i["call_id"] for i in sent if i.get("type") == "function_call"}
    outputs = {i["call_id"] for i in sent if i.get("type") == "function_call_output"}
    assert calls == outputs
    assert executed == []


# --- the ledger ----------------------------------------------------------------


@pytest.mark.parametrize("amount, runs", [(100.0, True), (900.0, False)])
async def test_ledger_shows_the_gate_held_before_the_tool(amount, runs):
    """The tool call id is the decision id for the gate, the tool and the denial."""
    ledger = VerbaLedger()
    executed: list[float] = []

    @function_tool
    def issue_refund(ctx: ToolContext, amount: float) -> str:
        """Issue a refund."""
        executed.append(amount)
        ledger.write_action(identity_key="refund-agent", action_name="issue_refund", decision_id=ctx.tool_call_id)
        return "ok"

    async def recorded(candidate) -> GammaEstimate:
        estimate = GammaEstimate(gamma_hat=REFUND_LIMIT / candidate["amount"])
        ledger.write_gate_decision(
            identity_key="refund-agent", primitive_name="refund-within-policy", estimate=estimate,
            gamma_threshold=ROBUST_GAMMA_DEFAULT_THRESHOLD, decision_id=candidate["decision_id"],
        )
        return estimate

    pre_node = PreNode(name="refund-within-policy", description="d", monitor=recorded)
    gate = VSLToolGate(
        {"issue_refund": OpenAIAgentsAdapter(identity_key="refund-agent").compile_pre_node(pre_node)},
        candidate_input_fn=lambda data: {**tool_arguments(data), "decision_id": data.context.tool_call_id},
    )
    agent = gate.gate_agent(
        Agent(name="refunds", model=scripted(("issue_refund", {"amount": amount})), tools=[issue_refund])
    )
    if runs:
        await Runner.run(agent, "refund", run_config=NO_TRACING)
    else:
        with pytest.raises(VSLGateDenied) as info:
            await Runner.run(agent, "refund", run_config=NO_TRACING)
        assert info.value.tool_call_id == "call-0"
    assert bool(executed) is runs
    assert ledger.enforcement("call-0") == Enforcement.BEFORE_ACTION
    assert ledger.verify_integrity()


# --- several tools in one turn ---------------------------------------------------


@pytest.mark.parametrize("config, lookup_runs", [(NO_TRACING, True), (ONE_AT_A_TIME, False)])
async def test_what_else_in_the_turn_runs_after_an_abort(config, lookup_runs):
    looked_up: list[str] = []

    @function_tool
    def lookup_order(order_id: str) -> str:
        """Look up an order."""
        looked_up.append(order_id)
        return "order"

    @function_tool
    def issue_refund(amount: float) -> str:
        """Issue a refund."""
        raise AssertionError("must not run")

    async def slow_denial(candidate):
        await asyncio.sleep(0.1)
        await cap_gate(candidate)

    model = scripted(("issue_refund", {"amount": 900.0}), ("lookup_order", {"order_id": "1234"}))
    agent = VSLToolGate({"issue_refund": slow_denial}).gate_agent(
        Agent(name="refunds", model=model, tools=[lookup_order, issue_refund])
    )
    with pytest.raises(VSLGateDenied):
        await Runner.run(agent, "refund", run_config=config)
    assert (looked_up == ["1234"]) is lookup_runs


# --- approvals --------------------------------------------------------------------


async def test_the_gate_runs_after_a_human_approves():
    """An approval does not override a gate."""
    agent, _, executed = _setup(900.0, needs_approval=True)
    result = await Runner.run(agent, "refund", run_config=NO_TRACING)
    assert len(result.interruptions) == 1
    state = result.to_state()
    state.approve(result.interruptions[0])
    with pytest.raises(VSLGateDenied):
        await Runner.run(agent, state, run_config=NO_TRACING)
    assert executed == []


async def test_pre_approval_guardrails_deny_before_asking_a_human():
    config = RunConfig(
        tracing_disabled=True, tool_execution=ToolExecutionConfig(pre_approval_tool_input_guardrails=True)
    )
    agent, _, executed = _setup(900.0, needs_approval=True)
    with pytest.raises(VSLGateDenied):
        await Runner.run(agent, "refund", run_config=config)
    assert executed == []


# --- other ways a tool reaches an agent ---------------------------------------------


async def test_guardrail_on_the_decorator():
    gate = VSLToolGate({"issue_refund": cap_gate})

    @function_tool(tool_input_guardrails=[gate.guardrail])
    def issue_refund(amount: float) -> str:
        """Issue a refund."""
        raise AssertionError("must not run")

    agent = Agent(name="refunds", model=scripted(("issue_refund", {"amount": 900.0})), tools=[issue_refund])
    await gate.verify_agent(agent)
    with pytest.raises(VSLGateDenied):
        await Runner.run(agent, "refund", run_config=NO_TRACING)


@pytest.mark.parametrize("key", ["issue_refund", "billing.issue_refund"])
async def test_namespaced_tool_is_gated(key):
    @function_tool
    def issue_refund(amount: float) -> str:
        """Issue a refund."""
        raise AssertionError("must not run")

    call = function_call("issue_refund", {"amount": 900.0}, call_id="c", namespace="billing")
    tools = tool_namespace(name="billing", description="Billing tools", tools=[issue_refund])
    agent = VSLToolGate({key: cap_gate}).gate_agent(
        Agent(name="refunds", model=ScriptedModel([[call]]), tools=tools)
    )
    with pytest.raises(VSLGateDenied) as info:
        await Runner.run(agent, "refund", run_config=NO_TRACING)
    assert info.value.tool_name == "billing.issue_refund"


async def test_an_agent_used_as_a_tool_can_itself_be_gated():
    inner = Agent(name="inner", model=ScriptedModel([]))
    tool = inner.as_tool(tool_name="delegate", tool_description="Delegate.")
    outer = VSLToolGate({"delegate": cap_gate}).gate_agent(
        Agent(name="outer", model=scripted(("delegate", {"input": "x"})), tools=[tool])
    )
    with pytest.raises(VSLGateDenied):
        await Runner.run(outer, "go", run_config=NO_TRACING)
    assert len(inner.model.calls) == 0


@pytest.mark.parametrize("propagate", [False, True])
async def test_a_denial_inside_an_agent_used_as_a_tool(propagate):
    """Pins the README's caveat: as_tool() turns an exception in the inner run
    into a tool message by default, so the outer caller is not told.
    failure_error_function=None lets VSLGateDenied through."""
    inner, _, executed = _setup(900.0)
    options = {"failure_error_function": None} if propagate else {}
    tool = inner.as_tool(tool_name="refunds", tool_description="Handle refunds.", **options)
    outer = Agent(name="outer", model=scripted(("refunds", {"input": "refund 900"})), tools=[tool])
    if propagate:
        with pytest.raises(VSLGateDenied):
            await Runner.run(outer, "go", run_config=NO_TRACING)
    else:
        assert (await Runner.run(outer, "go", run_config=NO_TRACING)).final_output == "done"
    assert executed == []


async def test_a_gated_agent_reached_by_handoff():
    refunds, _, executed = _setup(900.0)
    triage = Agent(name="triage", model=ScriptedModel([[function_call("transfer_to_refunds", {}, call_id="h")]]),
                   handoffs=[refunds])
    with pytest.raises(VSLGateDenied):
        await Runner.run(triage, "refund", run_config=NO_TRACING)
    assert executed == []


async def test_gating_an_agent_that_handoffs_already_point_at():
    """Pins the README's caveat: gate_agent returns a copy, so an existing
    handoff keeps reaching the ungated original. Changing its tools in place
    gates the handoff too."""
    refunded: list[float] = []

    @function_tool
    def issue_refund(amount: float) -> str:
        """Issue a refund."""
        refunded.append(amount)
        return "ok"

    def model():
        return ScriptedModel([
            [function_call("transfer_to_refunds", {}, call_id="h")],
            [function_call("issue_refund", {"amount": 900.0}, call_id="r")],
            [assistant_message("done")],
        ])

    refunds = Agent(name="refunds", tools=[issue_refund])
    triage = Agent(name="triage", handoffs=[handoff(refunds)])
    gate = VSLToolGate({"issue_refund": cap_gate})

    gate.gate_agent(refunds)
    await Runner.run(triage, "refund", run_config=RunConfig(model=model(), tracing_disabled=True))
    assert refunded == [900.0]

    refunds.tools = gate.gate_tools(refunds.tools)
    with pytest.raises(VSLGateDenied):
        await Runner.run(triage, "refund", run_config=RunConfig(model=model(), tracing_disabled=True))
    assert refunded == [900.0]
