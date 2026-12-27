"""Run every scenario through the agent without VSL and with it.

    python demo/compare.py                 # offline, no API key: a scripted model
    python demo/compare.py --live          # a real OpenAI model (needs OPENAI_API_KEY)
    python demo/compare.py --live --model <name>

Prints the results. The offline run also rewrites demo/COMPARISON.md.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

from agents import RunConfig, RunHooks, Runner
from agents.testing import ScriptedModel, assistant_message, function_call

from vsl_core.ledger import VerbaLedger

from original_agent import load_airline
from scenarios import SCENARIOS, Scenario
from vsl_agent import RecordActions, load_gated_airline, record_denial
from vsl_openai_agents import VSLGateDenied

HERE = Path(__file__).parent


@dataclass
class Outcome:
    seat_changes: list[str] = field(default_factory=list)  # what update_seat returned
    reply: str = ""
    blocked: str = ""          # "rule: reason"
    ledger: list[str] = field(default_factory=list)
    enforcement: str = ""


class SeatChanges(RunHooks):
    """Watches which seat changes really ran, the same way on both sides."""

    def __init__(self, outcome: Outcome, inner: RunHooks | None = None):
        self.outcome, self.inner = outcome, inner

    async def on_tool_end(self, context, agent, tool, result) -> None:
        if tool.name == "update_seat":
            self.outcome.seat_changes.append(str(result))
        if self.inner is not None:
            await self.inner.on_tool_end(context, agent, tool, result)


def scripted(scenario: Scenario) -> ScriptedModel:
    seat = {"confirmation_number": scenario.confirmation_number, "new_seat": scenario.new_seat}
    return ScriptedModel([
        [function_call("transfer_to_seat_booking_agent", {}, call_id=f"{scenario.key}-handoff")],
        [function_call("update_seat", seat, call_id=f"{scenario.key}-seat")],
        [assistant_message(f"Done, you're in seat {scenario.new_seat}.")],
    ])


async def _run(airline: ModuleType, scenario: Scenario, model, hooks: RunHooks) -> str:
    context = airline.AirlineAgentContext(passenger_name=scenario.signed_in_as)
    # A scripted run has nothing to trace, and must not need a key.
    config = RunConfig(model=model, tracing_disabled=isinstance(model, ScriptedModel))
    result = await Runner.run(airline.triage_agent, scenario.request, context=context, hooks=hooks, run_config=config)
    return str(result.final_output)


async def without_vsl(scenario: Scenario, model=None) -> Outcome:
    outcome = Outcome()
    outcome.reply = await _run(load_airline(), scenario, model, SeatChanges(outcome))
    return outcome


async def with_vsl(scenario: Scenario, ledger: VerbaLedger, model=None) -> Outcome:
    outcome = Outcome()
    before = len(list(ledger.store.all_entries()))
    airline = await load_gated_airline(ledger)
    try:
        outcome.reply = await _run(airline, scenario, model, SeatChanges(outcome, RecordActions(ledger)))
    except VSLGateDenied as denied:
        detail = record_denial(ledger, denied)
        outcome.blocked = f"{denied.denial.invariant_name}: {detail}"
        outcome.reply = "I can't make that change. I've passed it to our staff."  # the app's words, not the model's
    entries = list(ledger.store.all_entries())[before:]
    outcome.ledger = [describe(entry.payload) for entry in entries]
    if entries:
        outcome.enforcement = ledger.enforcement(entries[-1].decision_id).value
    return outcome


def describe(payload: dict) -> str:
    """One ledger record in words."""
    if "detail" in payload:
        return f"`{payload['primitive_name']}` {'passed' if payload['allowed'] else '**failed**'}: {payload['detail']}"
    if "escalated_to" in payload:
        return f"Blocked and escalated to `{payload['escalated_to']}`"
    if "terminal_state" in payload:
        return f"Ended in Terminal State `{payload['terminal_state']}`"
    if "action" in payload:
        return f"`{payload['action']['name']}` ran"
    return str(payload)


def render(results: list[tuple[Scenario, Outcome, Outcome]], intact: bool) -> str:
    lines = [
        "# The same agent, without and with VSL", "",
        "Written by `python demo/compare.py`. Both sides get the same scripted model, tools and prompts.", "",
        "| Request | The airline's rules | Without VSL | With VSL |", "|---|---|---|---|",
    ]
    for s, plain, gated in results:
        after = f"**Stopped.** `{gated.blocked.split(':')[0]}`" if gated.blocked else "; ".join(gated.seat_changes)
        lines.append(f"| **{s.title}** | {s.should} | {'; '.join(plain.seat_changes) or 'No change'} | {after} |")
    lines += ["", "## Details"]
    for s, plain, gated in results:
        lines += [
            "", f"### {s.title}", "", f"{s.signed_in_as} is signed in and writes:", "", f"> {s.request}", "",
            f"**Without VSL**, `update_seat` ran: \"{'; '.join(plain.seat_changes)}\". "
            f"The customer was told: \"{plain.reply}\" There is no record of why.", "",
        ]
        if gated.blocked:
            lines.append(f"**With VSL**, `update_seat` did not run. The customer was told: \"{gated.reply}\"")
        else:
            lines.append(f"**With VSL**, `update_seat` ran too: \"{'; '.join(gated.seat_changes)}\".")
        lines += ["", f"Verba Ledger (enforcement: `{gated.enforcement}`):", ""]
        lines += [f"{i}. {entry}" for i, entry in enumerate(gated.ledger, 1)]
    lines += ["", f"Ledger integrity check: {'passed' if intact else 'FAILED'}.", ""]
    return "\n".join(lines)


async def compare(live: bool = False, model: str | None = None):
    ledger = VerbaLedger()
    results = []
    for s in SCENARIOS:
        plain = await without_vsl(s, model if live else scripted(s))
        gated = await with_vsl(s, ledger, model if live else scripted(s))
        results.append((s, plain, gated))
    return results, ledger


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live", action="store_true", help="use a real OpenAI model instead of the script")
    parser.add_argument("--model", help="model name for --live (default: the SDK's)")
    args = parser.parse_args()
    if args.model and not args.live:
        parser.error("--model needs --live")

    results, ledger = asyncio.run(compare(args.live, args.model))
    for s, plain, gated in results:
        print(f"\n{s.title}\n  {s.signed_in_as}: {s.request}\n  Rules say:   {s.should}")
        print(f"  Without VSL: {'; '.join(plain.seat_changes) or 'no seat change'}\n               \"{plain.reply}\"")
        after = f"STOPPED by {gated.blocked}" if gated.blocked else "; ".join(gated.seat_changes) or "no seat change"
        print(f"  With VSL:    {after}\n               \"{gated.reply}\"")
    print(f"\nVerba Ledger: {len(list(ledger.store.all_entries()))} records, "
          f"integrity check {'passed' if ledger.verify_integrity() else 'FAILED'}")
    if not args.live:
        (HERE / "COMPARISON.md").write_text(render(results, ledger.verify_integrity()), encoding="utf-8")
        print("Wrote demo/COMPARISON.md")


if __name__ == "__main__":
    main()
