# Demo: the same agent, without and with VSL

This runs OpenAI's own [airline customer service example](https://github.com/openai/openai-agents-python/tree/v0.30.0/examples/customer_service)
twice: once as OpenAI wrote it, and once with VSL gates on its `update_seat` tool. The tools, prompts, handoffs and model are the same on both sides.

| Request | Without VSL | With VSL |
|---|---|---|
| Change someone else's booking | Changed | Stopped |
| A free upgrade to business | Changed | Stopped |
| A seat that is already taken | Changed | Stopped |
| A child in an exit row | Changed | Stopped |
| An ordinary seat change | Changed | Changed |

[COMPARISON.md](COMPARISON.md) has each request, what the customer was told, and the Verba Ledger record.

## Run it

From the root of this repo, with Python 3.10 or later. No API key needed:

```bash
pip install -e .
python demo/compare.py
```

To use a real OpenAI model, set `OPENAI_API_KEY` and run `python demo/compare.py --live`. A real model may refuse some of these requests itself, or ask a question first. With VSL the rules hold either way.

## Why the original lets these through

`update_seat` writes whatever confirmation number and seat the model gives it. The prompt tells the agent to ask for both, but nothing checks them. It is a teaching example, so that is no surprise, but real agents often start the same way.

## What VSL adds

`vsl_agent.py` puts five rules (vsl-core Invariants) in front of `update_seat`, using this repo's `VSLToolGate`. They run before the tool, and the first one that fails stops the run. Who is signed in comes from the app, not from the model. Every decision goes into the Verba Ledger with its reason, and a stopped request is handed to staff.

## What is real and what is made up

- **The agent** is OpenAI's code, unmodified, in `upstream/` (MIT License; see [UPSTREAM.md](upstream/UPSTREAM.md)).
- **The bookings and the airline's rules** are ours, in `policy.py`. The original has neither.
- **The model is scripted** by default: it does what the customer asks, so the run is repeatable. It shows what happens when a model gets it wrong, not how often one does.

## Files

| File | What it is |
|---|---|
| `original_agent.py` | Without VSL: loads the upstream agent unchanged |
| `vsl_agent.py` | With VSL: the same agent plus gates and a Verba Ledger |
| `policy.py` | Bookings and seat rules |
| `scenarios.py` | The five requests |
| `compare.py` | Runs both sides and writes `COMPARISON.md` |
| `test_demo.py` | Checks the results |
