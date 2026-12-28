# Changelog

What changed in each release, and why. Newest first.

## 0.1.0 (2026-12-29): first version

**Added:** `OpenAIAgentsAdapter`, a vsl-core `VSLAdapter` that passes `run_conformance_suite`, and
`VSLToolGate`, which runs compiled gates before named function tools through the OpenAI Agents
SDK's tool input guardrails.

- **Abort by default.** A denial raises `VSLGateDenied`, a subclass of the SDK's
  `ToolInputGuardrailTripwireTriggered`, so it reaches the caller of `Runner.run`, `run_sync` or
  `stream_events()` as itself. `on_denial="return_to_model"` uses `reject_content` instead.
- **Fail-closed on gate errors.** A gate that raises anything else, a rule that doesn't answer
  `True` or `False`, or arguments that aren't a JSON object never let the tool run.
- **Attaching is checked.** The SDK keeps guardrails on each tool, so a forgotten or misnamed gate
  would fail silently. `gate_agent` refuses a name with no function tool, `gate_tools` refuses
  hosted and built-in tools, and `verify_agent` checks a connected agent, MCP tools included.
- **Several gates per tool**, in order, first denial wins; accepts the `(name, gate)` pairs
  `Specification.compile()` returns, so a vsl-core governance spec drives the gate directly.
- **A before-and-after demo** in `demo/`: OpenAI's airline customer service example without VSL and
  with it, offline.

Tested against openai-agents 0.22.3, 0.23.1 and 0.30.0 and vsl-core 0.6.0. The tests pin
SDK behaviour the README relies on: gates run after a human approval, an ungated tool in the same
turn still runs after an abort unless tools run one at a time, and `as_tool()` hides an inner
agent's denial unless `failure_error_function=None`.
