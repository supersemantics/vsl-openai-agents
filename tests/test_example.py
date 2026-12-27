"""Runs examples/refund_agent.py's own code with a scripted model."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from agents import set_tracing_disabled
from agents.testing import ScriptedModel, assistant_message, function_call

from vsl_core.ledger import Enforcement, VerbaLedger

EXAMPLE = Path(__file__).parent.parent / "examples" / "refund_agent.py"


async def test_the_example_refunds_denies_and_blocks(capsys):
    set_tracing_disabled(True)
    spec = importlib.util.spec_from_file_location("refund_agent_example", EXAMPLE)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)

    ledger = VerbaLedger()
    agent = example.build_agent(ledger)
    for request, (call_id, amount) in zip(example.REQUESTS, [("a", 250), ("b", 480), ("c", 5000)]):
        call = function_call("issue_refund", {"amount": amount, "order_id": "A-1"}, call_id=call_id)
        model = ScriptedModel([[call], [assistant_message("Refunded.")]])
        await example.handle(agent.clone(model=model), ledger, request)

    printed = capsys.readouterr().out
    assert [printed.count(text) for text in ("Agent: Refunded.", "DENIED (budget)", "BLOCKED (hard cap)")] == [1, 1, 1]
    assert {ledger.enforcement(c) for c in "abc"} == {Enforcement.BEFORE_ACTION}
    assert ledger.verify_integrity()
