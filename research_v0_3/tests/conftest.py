import os
from pathlib import Path
import pytest

@pytest.fixture(scope="session")
def dataset_root():
    return Path(os.environ.get("ADAPTIVE_TUTOR_DATA_ROOT", Path(__file__).resolve().parents[1])).resolve()
