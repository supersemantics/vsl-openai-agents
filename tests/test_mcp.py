"""A real local MCP server over stdio, gated through the server's own
tool_input_guardrails."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from agents import Agent, Runner
from agents.mcp import MCPServerStdio

from vsl_openai_agents import VSLGateDenied, VSLToolGate

from .helpers import NO_TRACING, cap_gate, scripted, tool_outputs

SERVER = {"command": sys.executable, "args": [str(Path(__file__).parent / "refund_mcp_server.py")]}


async def test_mcp_tool_is_gated():
    gate = VSLToolGate({"issue_refund": cap_gate})
    async with MCPServerStdio(params=SERVER, tool_input_guardrails=[gate.guardrail]) as server:
        model = scripted(("issue_refund", {"amount": 100.0}))
        agent = gate.gate_agent(Agent(name="refunds", model=model, mcp_servers=[server]))
        await gate.verify_agent(agent)
        await Runner.run(agent, "refund", run_config=NO_TRACING)
        assert "REFUNDED 100.0" in str(tool_outputs(model))

        denied = agent.clone(model=scripted(("issue_refund", {"amount": 900.0})))
        with pytest.raises(VSLGateDenied):
            await Runner.run(denied, "refund", run_config=NO_TRACING)


async def test_an_ungated_mcp_server_is_caught():
    gate = VSLToolGate({"issue_refund": cap_gate})
    async with MCPServerStdio(params=SERVER) as server:
        agent = Agent(name="refunds", mcp_servers=[server])
        with pytest.raises(ValueError):
            gate.gate_agent(agent)
        with pytest.raises(ValueError, match="without this gate"):
            await gate.verify_agent(agent)


async def test_verify_agent_catches_names_changed_by_the_server_prefix():
    """include_server_in_tool_names renames MCP tools, so a gate on the plain
    name would never run."""
    gate = VSLToolGate({"issue_refund": cap_gate})
    async with MCPServerStdio(params=SERVER, name="billing", tool_input_guardrails=[gate.guardrail]) as server:
        agent = Agent(name="refunds", mcp_servers=[server], mcp_config={"include_server_in_tool_names": True})
        with pytest.raises(ValueError, match="no function tool"):
            await gate.verify_agent(agent)
