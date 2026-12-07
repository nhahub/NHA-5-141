import hashlib
import tarfile
from pathlib import Path

from sagemaker.package_model import package

ROOT = Path(__file__).resolve().parents[1]


def test_sagemaker_archive_contains_unchanged_model_and_policy(tmp_path):
    archive, digest = package(tmp_path / "model.tar.gz")
    with tarfile.open(archive, "r:gz") as tar:
        assert set(tar.getnames()) == {"calibrated_model.joblib", "threshold.json"}
        model_bytes = tar.extractfile("calibrated_model.joblib").read()
        threshold_bytes = tar.extractfile("threshold.json").read()

    assert digest == hashlib.sha256(model_bytes).hexdigest()
    assert model_bytes == (ROOT / "results" / "calibrated_model.joblib").read_bytes()
    assert threshold_bytes == (ROOT / "results" / "threshold.json").read_bytes()
