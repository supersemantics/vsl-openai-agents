"""VSLToolGate: applies compiled VSL gates before an OpenAI Agents SDK function
tool runs.

vsl-core does not intercept anything on its own: a compiled gate only ever
raises or returns, on demand, when called. VSLToolGate is that call site, made
reusable for the SDK's tool input guardrails. The SDK awaits a function tool's
``tool_input_guardrails`` immediately before the tool's body, so every gate
completes strictly before the guarded tool's side effect (F1 pre-commitment).

Attaching it
------------
Guardrails live on each tool, not on the agent or the run, so a gate that was
never attached fails silently. ``gate_agent(agent)`` attaches the gate and
refuses if a gated name has no function tool on that agent.

How a denial reaches your code
------------------------------
By default (``on_denial="abort"``) a denial raises ``VSLGateDenied``. It is a
``ToolInputGuardrailTripwireTriggered``, so it is an ``AgentsException``, which
the SDK passes through unwrapped to the caller of ``Runner.run``,
``Runner.run_sync`` or ``stream_events()``:

    try:
        result = await Runner.run(agent, "Refund 900 to order 1234")
    except VSLGateDenied as denied:
        print(denied.denial.reason)

``on_denial="return_to_model"`` uses the SDK's ``reject_content`` instead: the
model is told the call was denied and the run continues. The tool still never
runs, but your code is not told about the denial.

If a gate itself fails (a monitor that raises something other than a denial),
VSLToolGate fails closed in both modes: ``"abort"`` raises ``VSLGateError``
chained to the error, ``"return_to_model"`` rejects the call.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Literal, Union

from agents import (
    Agent,
    FunctionTool,
    RunContextWrapper,
    Tool,
    ToolGuardrailFunctionOutput,
    ToolInputGuardrail,
    ToolInputGuardrailData,
    ToolInputGuardrailTripwireTriggered,
)

from vsl_core.conformance.protocol import CompiledGate
from vsl_core.exceptions import AutomationDeniedException

OnDenial = Literal["abort", "return_to_model"]
_ON_DENIAL_VALUES = ("abort", "return_to_model")

# A tool's gates: one compiled gate, a list of them, or the (name, gate) pairs
# vsl_core.spec's Specification.compile() returns for a decision point.
GateSpec = Union[CompiledGate, Sequence[Union[CompiledGate, "tuple[str, CompiledGate]"]]]


class VSLGateError(ToolInputGuardrailTripwireTriggered):
    """A VSL gate failed (not a denial) and the tool was not run unguarded.

    An ``AgentsException``, so it reaches the caller of the run as itself. The
    gate's own error is ``original_exception`` and ``__cause__``. ``tool_name``
    and ``tool_call_id`` identify the call that did not run.
    """

    def __init__(
        self,
        error: Exception,
        *,
        guardrail: ToolInputGuardrail[Any],
        tool_name: str,
        tool_call_id: str | None = None,
    ) -> None:
        output = ToolGuardrailFunctionOutput.raise_exception(
            output_info={"tool_name": tool_name, "error": str(error)}
        )
        super().__init__(guardrail=guardrail, output=output)
        self.original_exception = error
        self.tool_name = tool_name
        self.tool_call_id = tool_call_id
        self.args = (f"VSL gate for '{tool_name}' failed; not running the tool unguarded: {error}",)


class VSLGateDenied(VSLGateError):
    """A VSL gate denied a tool call and the run was aborted, fail-closed.

    ``denial`` is the gate's own ``AutomationDeniedException`` (or the more
    specific ``InvariantViolation``); it is also ``__cause__`` and
    ``original_exception``.
    """

    def __init__(
        self,
        denial: AutomationDeniedException,
        *,
        guardrail: ToolInputGuardrail[Any],
        tool_name: str,
        tool_call_id: str | None = None,
    ) -> None:
        super().__init__(denial, guardrail=guardrail, tool_name=tool_name, tool_call_id=tool_call_id)
        self.denial = denial
        self.args = (f"VSL gate denied tool call '{tool_name}': {denial}",)


def tool_arguments(data: ToolInputGuardrailData) -> dict[str, Any]:
    """The tool call's arguments as a dict, parsed from the JSON the model sent.
    The default ``candidate_input_fn``.

    An empty string (a tool with no parameters) gives ``{}``. Anything else that
    is not a JSON object raises ``ValueError``, which VSLToolGate treats as a
    gate failure, so the tool does not run.
    """
    raw = data.context.tool_arguments
    arguments = json.loads(raw) if raw else {}
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments are not a JSON object.")
    return arguments


def _normalise(tool_name: str, gates: GateSpec) -> tuple[CompiledGate, ...]:
    items: Sequence[Any] = [gates] if callable(gates) else gates
    result: list[CompiledGate] = []
    for item in items:
        if isinstance(item, tuple) and len(item) == 2 and callable(item[1]):
            item = item[1]
        if not callable(item):
            raise TypeError(f"Gate for tool '{tool_name}' is not callable: {item!r}.")
        result.append(item)
    if not result:
        raise ValueError(f"Tool '{tool_name}' has an empty gate list; leave it out to keep it ungated.")
    return tuple(result)


class VSLToolGate:
    """Applies VSL gates to an agent's function tools before they run.

    ``gates_by_tool_name`` maps a tool name to its gates: one compiled gate, a
    list of them (run in order, the first denial wins), or the (name, gate)
    pairs ``vsl_core.spec``'s ``Specification.compile()`` returns. For a tool in
    a ``tool_namespace()``, use its plain name or ``namespace.name``; the
    qualified name wins if both are mapped. Tools not in the mapping pass
    through ungated.

    Attach it with ``gate_agent(agent)`` or ``gate_tools(tools)``, or put
    ``gate.guardrail`` in ``tool_input_guardrails`` on a tool or MCP server.

    ``candidate_input_fn`` extracts what the gates evaluate from the SDK's
    ``ToolInputGuardrailData``; it defaults to ``tool_arguments``.
    """

    def __init__(
        self,
        gates_by_tool_name: Mapping[str, GateSpec],
        *,
        candidate_input_fn: Callable[[ToolInputGuardrailData], Any] | None = None,
        on_denial: OnDenial = "abort",
        name: str = "vsl-tool-gate",
    ) -> None:
        if on_denial not in _ON_DENIAL_VALUES:
            raise ValueError(f"on_denial must be one of {_ON_DENIAL_VALUES}, got {on_denial!r}.")
        if not gates_by_tool_name:
            raise ValueError("gates_by_tool_name is empty: VSLToolGate would gate nothing.")
        if not name:
            raise ValueError("name must be a non-empty string.")
        self._gates = {tool: _normalise(tool, gates) for tool, gates in gates_by_tool_name.items()}
        self._extract = candidate_input_fn or tool_arguments
        self._on_denial = on_denial
        self._guardrail: ToolInputGuardrail[Any] = ToolInputGuardrail(
            guardrail_function=self._before_tool_call, name=name
        )

    @property
    def guardrail(self) -> ToolInputGuardrail[Any]:
        """The SDK guardrail, for ``tool_input_guardrails=[...]`` on a
        ``@function_tool`` or an MCP server."""
        return self._guardrail

    @property
    def gated_tools(self) -> frozenset[str]:
        return frozenset(self._gates)

    def gate_tools(self, tools: Iterable[Tool]) -> list[Tool]:
        """The same tools, with each gated one replaced by a gated copy.

        Raises ``TypeError`` if a gated name belongs to a tool the SDK runs no
        input guardrails for (hosted and built-in tools). A gated name that is
        not in ``tools`` is not an error here; ``gate_agent`` checks that.
        """
        result: list[Tool] = []
        for tool in tools:
            if self._key_for_tool(tool) is None:
                result.append(tool)
            elif not isinstance(tool, FunctionTool):
                raise TypeError(
                    f"Tool '{tool.name}' is a {type(tool).__name__}. The OpenAI Agents SDK runs input "
                    "guardrails only for function tools, so VSLToolGate cannot gate it."
                )
            elif self._is_attached(tool.tool_input_guardrails):
                result.append(tool)
            else:
                gated = copy.copy(tool)
                gated.tool_input_guardrails = [*(tool.tool_input_guardrails or []), self._guardrail]
                result.append(gated)
        return result

    def gate_agent(self, agent: Agent[Any]) -> Agent[Any]:
        """A copy of ``agent`` whose gated tools carry this gate.

        Raises ``ValueError`` if a gated name has no tool on the agent, so a
        renamed tool cannot silently lose its gate. The exception is an agent
        with an MCP server that carries ``gate.guardrail``: its tools are not
        known until it is connected, so check it with ``verify_agent``.
        Agents reached by handoff or ``as_tool()`` are not changed; gate each one.
        """
        tools = self.gate_tools(agent.tools)
        missing = self.gated_tools - {self._key_for_tool(tool) for tool in tools}
        if missing and not any(
            self._is_attached(getattr(server, "tool_input_guardrails", None)) for server in agent.mcp_servers
        ):
            raise ValueError(self._missing_message(agent, missing))
        return agent.clone(tools=tools)

    async def verify_agent(self, agent: Agent[Any], *, context: Any = None) -> None:
        """Raise ``ValueError`` unless every gated name is an enabled function
        tool on ``agent`` that carries this gate, MCP tools included.

        Asks the SDK for the agent's tools, so MCP servers must be connected.
        ``context`` is passed to tools' ``is_enabled`` functions and MCP filters.
        """
        tools = await agent.get_all_tools(RunContextWrapper(context))
        # Every tool under a gated name must carry the gate, not just one of them.
        ungated = [
            tool.name
            for tool in tools
            if self._key_for_tool(tool) is not None
            and not (isinstance(tool, FunctionTool) and self._is_attached(tool.tool_input_guardrails))
        ]
        if ungated:
            raise ValueError(f"Agent '{agent.name}' has gated tools without this gate attached: {sorted(ungated)}.")
        missing = self.gated_tools - {self._key_for_tool(tool) for tool in tools}
        if missing:
            raise ValueError(self._missing_message(agent, missing))

    def _missing_message(self, agent: Agent[Any], missing: Iterable[str]) -> str:
        return (
            f"Agent '{agent.name}' has no function tool named {sorted(missing)}, so those gates would never "
            "run. Check the names (handoffs are not function tools). For MCP tools, pass "
            "tool_input_guardrails=[gate.guardrail] to the MCP server."
        )

    def _is_attached(self, guardrails: Sequence[Any] | None) -> bool:
        return any(guardrail is self._guardrail for guardrail in guardrails or ())

    def _key(self, name: str, qualified_name: str) -> str | None:
        if qualified_name in self._gates:
            return qualified_name
        return name if name in self._gates else None

    def _key_for_tool(self, tool: Tool) -> str | None:
        return self._key(tool.name, getattr(tool, "qualified_name", tool.name))

    async def _before_tool_call(self, data: ToolInputGuardrailData) -> ToolGuardrailFunctionOutput:
        """The guardrail function. The SDK awaits this before the tool runs."""
        context = data.context
        key = self._key(context.tool_name, context.qualified_tool_name)
        if key is None:
            return ToolGuardrailFunctionOutput.allow()

        call = {
            "guardrail": self._guardrail,
            "tool_name": context.qualified_tool_name,
            "tool_call_id": context.tool_call_id,
        }
        try:
            candidate = self._extract(data)
            for gate in self._gates[key]:
                await gate(candidate)
        except AutomationDeniedException as denial:
            if self._on_denial == "abort":
                raise VSLGateDenied(denial, **call) from denial
            return ToolGuardrailFunctionOutput.reject_content(
                f"DENIED: {denial.reason}. The tool was not run.",
                output_info={"tool_name": context.qualified_tool_name, "reason": denial.reason},
            )
        except Exception as error:
            if self._on_denial == "abort":
                raise VSLGateError(error, **call) from error
            return ToolGuardrailFunctionOutput.reject_content(
                f"VSL gate for '{context.qualified_tool_name}' failed; the tool was not run.",
                output_info={"tool_name": context.qualified_tool_name, "error": str(error)},
            )

        # Only reached if every gate returned normally (F1 pre-commitment).
        return ToolGuardrailFunctionOutput.allow()
