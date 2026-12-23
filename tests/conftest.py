from pathlib import Path

import pytest

from _helpers import ROOT


@pytest.fixture(scope="session")
def model_root() -> Path:
    return ROOT / "models"
