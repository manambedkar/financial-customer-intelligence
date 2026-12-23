import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fci import demo  # noqa: E402


@pytest.fixture(scope="session")
def small():
    return demo.generate(n_customers=1500, months=14, seed=7)


@pytest.fixture(scope="session")
def results(small):
    from fci import pipeline
    return pipeline.run(*small)


@pytest.fixture(scope="session")
def assistant(results):
    from fci.ask import Assistant
    return Assistant(results.customers)
