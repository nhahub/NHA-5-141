"""Package the current checked-in model unchanged for SageMaker model artifacts."""
import argparse
import hashlib
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def package(output):
    output = Path(output).resolve()
    model = ROOT / "results" / "calibrated_model.joblib"
    threshold = ROOT / "results" / "threshold.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w:gz") as archive:
        archive.add(model, arcname="calibrated_model.joblib")
        archive.add(threshold, arcname="threshold.json")
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    return output, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(ROOT / "sagemaker" / "build" / "model.tar.gz"))
    args = parser.parse_args()
    path, digest = package(args.output)
    print(f"Wrote SageMaker model archive: {path}")
    print(f"calibrated_model.joblib SHA256: {digest}")


if __name__ == "__main__":
    main()
