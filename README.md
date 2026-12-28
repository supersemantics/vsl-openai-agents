# vsl-openai-agents

An [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/) (`openai-agents`) adapter for [vsl-core](https://github.com/supersemantics/VSL-Core): implements `vsl_core.conformance.protocol.VSLAdapter` and provides `VSLToolGate`, which gates the function tool calls an `Agent` makes before they fire.

Requires vsl-core 0.6 and openai-agents 0.22.3 or later.

Is:

- A `VSLAdapter` implementation (`OpenAIAgentsAdapter`) that passes `vsl_core.conformance.suite.run_conformance_suite` with an empty result.
- `VSLToolGate`, an SDK tool input guardrail that awaits the compiled gates before the tool runs, so each gate completes strictly before the guarded tool's side effect (F1 pre-commitment), and makes a denial abort the run fail-closed.
- A home for vsl-core governance specs: `Specification.compile()` hands a decision point's gates straight to `VSLToolGate`.

Is not:

- A replacement for `vsl-core`: the PreNode/Invariant/Fallback/TerminalState constructs, the ledger and the governance vocabulary all live there. This package only compiles and wires them into the SDK.
- Automatic interception. The gate must be attached to each agent whose tools it guards.
- A gate for every kind of tool. See [What can be gated](#what-can-be-gated).

## See the difference

[`demo/`](https://github.com/supersemantics/vsl-openai-agents/tree/HEAD/demo) runs OpenAI's own airline customer service example without VSL and then with it. Without VSL the agent changes a stranger's booking, gives away a business seat, double-books a seat and puts a child in an exit row. With VSL each of those is stopped before the tool runs, and an ordinary seat change still goes through. The demo uses a scripted model, so it needs no API key:

```bash
pip install -e .
python demo/compare.py
```

## Install

```bash
pip install vsl-openai-agents
```

This installs vsl-core (`super-semantics-vsl`, imported as `vsl_core`) and `openai-agents` (imported as `agents`) with it. From a local clone of this repo: `pip install -e ".[dev]"`.

## Usage

```python
from agents import Agent, Runner, function_tool

from vsl_core.constructs import PreNode
from vsl_core.metrics import ROBUST_GAMMA_DEFAULT_THRESHOLD, GammaEstimate
from vsl_openai_agents import OpenAIAgentsAdapter, VSLGateDenied, VSLToolGate

REFUND_LIMIT = 500.0

@function_tool
def issue_refund(amount: float) -> str:
    """Issue a refund.

    Args:
        amount: Refund amount in USD.
    """
    return f"Refunded {amount}"

async def refund_headroom(candidate) -> GammaEstimate:
    amount = float(candidate.get("amount", 0.0))
    # A ratio where 1.0 is break-even; 0.0 for a missing amount, so the gate fails closed.
    return GammaEstimate(gamma_hat=REFUND_LIMIT / amount if amount > 0 else 0.0)

refund_gate = OpenAIAgentsAdapter(identity_key="refund-agent").compile_pre_node(PreNode(
    name="refund-within-policy",
    description="Refunds must stay comfortably inside the policy limit.",
    monitor=refund_headroom,
    gamma_threshold=ROBUST_GAMMA_DEFAULT_THRESHOLD,
))

gate = VSLToolGate({"issue_refund": refund_gate})
agent = gate.gate_agent(Agent(
    name="Refund agent",
    instructions="Use issue_refund to process refund requests.",
    tools=[issue_refund],
))

try:
    result = Runner.run_sync(agent, "Refund 900 to order 1234")
except VSLGateDenied as denied:
    print(f"Refund denied before it ran: {denied.denial.reason}")
```

`compile_invariant` works the same way with an `Invariant`. Its denial carries the more specific `InvariantViolation` as `denied.denial`.

A tool can have one gate or a list of them; they run in list order and the first denial wins. Tools not in the mapping pass through ungated:

```python
VSLToolGate({"issue_refund": [cap_gate, budget_gate], "email_customer": recipient_gate})
```

## Attaching the gate

The SDK keeps guardrails on each tool, not on the agent or the run, so a gate that was never attached fails silently. Use the method that checks:

- `gate.gate_agent(agent)` returns a copy of the agent with its gated tools replaced by gated copies. It raises `ValueError` if a gated name has no function tool on the agent, so a typo or a renamed tool can't drop a gate.
- `gate.gate_tools(tools)` does the same for a list of tools, without the check for missing names.
- `gate.guardrail` is the SDK guardrail itself, for `@function_tool(tool_input_guardrails=[gate.guardrail])` or an MCP server.
- `await gate.verify_agent(agent)` asks the SDK for the agent's enabled tools, MCP tools included, and raises `ValueError` if any gated name is missing or doesn't carry the gate.

For local MCP servers, give the server the guardrail. Its tools are only known once it is connected, so check with `verify_agent` then:

```python
async with MCPServerStdio(params=..., tool_input_guardrails=[gate.guardrail]) as server:
    agent = gate.gate_agent(Agent(name="Refund agent", mcp_servers=[server]))
    await gate.verify_agent(agent)
```

With `mcp_config={"include_server_in_tool_names": True}` the SDK renames MCP tools, and gates must use the new names. `verify_agent` catches this too.

A tool in a `tool_namespace()` matches its plain name or `namespace.name`.

## What can be gated

The SDK runs tool input guardrails for function tools only:

| Gated | Not gated by the SDK's guardrails |
| --- | --- |
| `@function_tool` tools | Hosted tools: `WebSearchTool`, `FileSearchTool`, `HostedMCPTool`, `CodeInterpreterTool`, `ImageGenerationTool` |
| Tools from local MCP servers | Built-in execution tools: `ComputerTool`, `ShellTool`, `LocalShellTool`, `ApplyPatchTool` |
| Agents used as tools (`agent.as_tool()`) | Handoffs |

`gate_agent` and `gate_tools` raise `TypeError` for a tool in the right-hand column, and `gate_agent` raises `ValueError` for a handoff, rather than leave you with a gate that never runs. To gate one of those actions, wrap it in a function tool.

## How a denial reaches your code

By default (`on_denial="abort"`) a denial raises `VSLGateDenied`. It subclasses the SDK's `ToolInputGuardrailTripwireTriggered`, so it reaches the caller of `Runner.run(...)`, `Runner.run_sync(...)` or `result.stream_events()` as itself, and code that already handles guardrail tripwires catches it.

- `denied.denial` is the gate's `AutomationDeniedException` or `InvariantViolation` (also the exception's `__cause__`).
- `denied.tool_name` and `denied.tool_call_id` identify the call that did not run.
- The model is not called again, and the agent can be used again afterwards. With a session, the aborted turn's tool call is not saved, so the next turn works.

`on_denial="return_to_model"` uses the SDK's `reject_content` instead: the model gets the denial reason as the tool's output and the run continues. The tool still never runs. Use it only when you want the model to explain the refusal or take another route, knowing that no exception reaches your code. The rejection is listed in `result.tool_input_guardrail_results`.

A gate that fails for another reason (a monitor raising `RuntimeError`, or tool arguments that aren't a JSON object) raises `VSLGateError` in `"abort"` mode and rejects the call in `"return_to_model"` mode, so the tool never runs unguarded. `VSLGateDenied` is a subclass of `VSLGateError`, so `except VSLGateError` catches both.

### Agents used as tools

`agent.as_tool()` turns any exception in the inner run into a message for the outer model. A denial inside the inner agent still stops the tool, but your code isn't told. Pass `failure_error_function=None` to let `VSLGateDenied` through:

```python
refunds = gate.gate_agent(refund_agent)
refund_tool = refunds.as_tool(tool_name="refunds", tool_description="Handle refunds.",
                              failure_error_function=None)
```

### Handoffs

Gate each agent that has guarded tools, including those reached by handoff. `gate_agent` returns a copy, and a handoff created earlier still points at the ungated original. So gate an agent before you build handoffs to it, or, if the handoffs already exist, change its tools in place:

```python
refund_agent.tools = gate.gate_tools(refund_agent.tools)
await gate.verify_agent(refund_agent)
```

## What else in the turn runs

When the model asks for several tools in one turn, each gated tool's gates still run before that tool. By default the SDK starts the turn's tools together, so an ungated tool in the same turn can still run when a gated one aborts. To stop everything after the denial, run them one at a time:

```python
from agents import RunConfig, ToolExecutionConfig

config = RunConfig(tool_execution=ToolExecutionConfig(max_function_tool_concurrency=1))
await Runner.run(agent, "Refund 900 to order 1234", run_config=config)
```

## Human approval

For a tool with `needs_approval`, the SDK runs the gates after a person approves and right before the tool, so an approval doesn't override a gate. To deny before anyone is asked, set `ToolExecutionConfig(pre_approval_tool_input_guardrails=True)`. An approved call is then gated twice, and a monitor that writes to a ledger records both.

## What the gates evaluate

By default a gate's candidate is `tool_arguments(data)`: the arguments the model sent, parsed from JSON. These are the raw arguments, before the SDK applies the tool's defaults and type conversion, so a monitor should treat a missing argument as a failure.

Pass `candidate_input_fn` to add more. It receives the SDK's `ToolInputGuardrailData`; `data.context.context` is your run context, the place for facts the model must not supply itself:

```python
VSLToolGate(
    {"issue_refund": gates},
    candidate_input_fn=lambda data: {**tool_arguments(data), "decision_id": data.context.tool_call_id},
)
```

## Using a governance spec

vsl-core's `vsl-governance.yaml` names decision points and the gates on each. Name a decision point after the tool it guards, and `Specification.compile()` gives you its gates, in the spec's order, ready for `VSLToolGate`. With the `candidate_input_fn` above:

```python
from vsl_core.spec import build_spec  # reading YAML needs: pip install "super-semantics-vsl[spec]"

spec = build_spec("refund-agent.yaml")
gates = spec.compile(OpenAIAgentsAdapter(identity_key="refund-agent"), "issue_refund",
                     ledger=ledger, decision_id=lambda candidate: candidate["decision_id"])
```

With `ledger=`, vsl-core records every gate decision itself, so the rule and monitor functions stay pure. `tests/test_spec.py` runs vsl-core's own refund example spec through a real agent.

## Writing gate values honestly

vsl-core never measures Gamma: your monitor computes `gamma_hat` and the gate only compares it, passing when it is strictly above `max(threshold, 1 + delta_estimation_error)`.

- Build it as a ratio where 1.0 is break-even: a limit divided by the requested amount, a judge's score divided by its break-even score.
- Return `0.0` when the input is missing or unreadable, so the gate fails closed.
- Never pass a raw 0–1 confidence, or a confidence the model supplies in the tool's own arguments.
- Keep thresholds above 1.0 (`ROBUST_GAMMA_HIGH_STAKES_THRESHOLD`, 1.2, for payments, medical and legal actions). For a rule that must never be broken, use an `Invariant`.

## `VSLToolGate` doesn't consume `Fallback`

A `PreNode`'s `Fallback` is policy data only here: on denial `VSLToolGate` acts once, immediately, with no retry loop. `compile_pre_node` warns (`UserWarning`) when a `Fallback` asks for retries, so this can't be silently assumed. A Fallback that denies at once (`on_failure="AUTOMATION_DENIED"` or `max_retries=0`) is what `VSLToolGate` does anyway, so it compiles without a warning.

## Recording decisions: the ledger doesn't write itself

Nothing in this package writes to a `VerbaLedger`. That is the application's choice, and vsl-core's conformance contract forbids an adapter from making it. Either pass `ledger=` to `Specification.compile()`, or record each gate's decision from inside its monitor or rule with `write_gate_decision()`:

- For a PreNode, pass the monitor's `GammaEstimate` and the PreNode's `gamma_threshold`. `allowed` is then computed with the same check the gate makes, and a contradiction is refused.
- For an Invariant, pass `allowed=holds`.
- Pass a `decision_id` to group a decision's records. The SDK's tool call id works well: the gates get it through `candidate_input_fn`, the tool reads `ctx.tool_call_id` from its `ToolContext`, and a denial has `denied.tool_call_id`.

To show whether each gate held before its tool, also record the tool call from the tool's body:

```python
from agents.tool_context import ToolContext

@function_tool
def issue_refund(ctx: ToolContext, amount: float) -> str:
    """Issue a refund."""
    ledger.write_action(identity_key="refund-agent", action_name="issue_refund", decision_id=ctx.tool_call_id)
    ...
```

`ledger.enforcement(decision_id)` then returns `BEFORE_ACTION`, `AFTER_ACTION` or `NOT_OBSERVED`, computed from the order of the records.

A denied gate's record flags drift, so follow it from your `except VSLGateDenied` block with a `PRE_NODE` entry (the block) and, for an Invariant, the `TERMINAL` entry it ends in, as `examples/refund_agent.py` does. `ledger.audit()` then still lists the `VERIFICATION` and human-authorised transition a reviewer owes. An agent with no ledger calls produces working gates and no audit trail, and this package won't warn you.

## Example

`examples/refund_agent.py` runs a refund agent with a hard-cap Invariant and a budget PreNode on `issue_refund`, three requests (allowed, denied, blocked), and prints each denial's enforcement and the ledger's integrity. It needs `OPENAI_API_KEY`.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests need no API key: they drive the SDK's own `Runner` with its scripted test model, and a real local MCP server over stdio. Realtime and voice agents are not covered by them.

## License

Apache License 2.0. See [LICENSE](https://github.com/supersemantics/vsl-openai-agents/blob/HEAD/LICENSE). The OpenAI example in `demo/upstream/` is under its own [MIT License](https://github.com/supersemantics/vsl-openai-agents/blob/HEAD/demo/upstream/LICENSE).
