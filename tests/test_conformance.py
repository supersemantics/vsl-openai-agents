from vsl_core.conformance.suite import run_conformance_suite
from vsl_openai_agents import OpenAIAgentsAdapter


def test_conformance_suite_passes():
    failures = run_conformance_suite(OpenAIAgentsAdapter())
    assert failures == [], "\n".join(failures)
