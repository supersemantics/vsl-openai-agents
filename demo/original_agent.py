"""WITHOUT VSL: OpenAI's airline customer service example, unchanged.

A triage agent hands seat changes to a seat booking agent, whose update_seat
tool writes whatever confirmation number and seat the model gives it.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

UPSTREAM = Path(__file__).parent / "upstream"


def load_airline() -> ModuleType:
    """A fresh copy of the upstream module, so the two versions share no agents."""
    sys.path.insert(0, str(UPSTREAM))  # the example imports examples.auto_mode
    try:
        path = UPSTREAM / "examples" / "customer_service" / "main.py"
        spec = importlib.util.spec_from_file_location("airline_customer_service", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module  # pydantic resolves the context's annotations through this
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(UPSTREAM))
