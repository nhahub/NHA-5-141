from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from threading import Event

import pandas as pd
import pytest


SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))
import benchmark_context_models as benchmark  # noqa: E402


CANONICAL_LABELS = tuple(sorted(benchmark.load_canonical_labels()))
LABEL_A, LABEL_B, TRAIN_ONLY, VALIDATION_ONLY, TEST_ONLY = CANONICAL_LABELS[:5]


def row(question_id, label, student_id, *, status="diagnosed_single", prefix="answer"):
    text = f"{prefix} shared explanation {label.lower()}"
    return {
        "question_id": question_id,
        "student_id": student_id,
        "student_answer": text,
        "diagnosis_status": status,
        "primary_misconception_id": label,
        "input_answer_only": text,
        "input_question_answer": f"question context {text}",
        "input_question_concept_answer": f"question concept context {text}",
    }


def split_fixture():
    return {
        "train": pd.DataFrame([
            row("tr-a", LABEL_A, "tr-1", prefix="trainmarker"),
            row("tr-a", LABEL_A, "tr-2", prefix="trainmarker"),
            row("tr-b", LABEL_B, "tr-3", prefix="trainmarker"),
            row("tr-b", LABEL_B, "tr-4", prefix="trainmarker"),
            row("tr-c", TRAIN_ONLY, "tr-5"),
            row("tr-meta", "", "tr-6", status="unclassified_error"),
        ]),
        "validation": pd.DataFrame([
            row("va-a", LABEL_A, "va-1", prefix="validationmarker"),
            row("va-b", LABEL_B, "va-2", prefix="validationmarker"),
            row("va-d", VALIDATION_ONLY, "va-3"),
        ]),
        "test_unseen_questions": pd.DataFrame([
            row("te-a", LABEL_A, "te-1", prefix="testmarker"),
            row("te-b", LABEL_B, "te-2", prefix="testmarker"),
            row("te-e", TEST_ONLY, "te-3"),
        ]),
    }


def test_shared_label_filtering_applies_one_set_to_every_split_and_reports_exclusions():
    filtered, labels, report = benchmark.prepare_evaluation_splits(split_fixture())

    assert labels == tuple(sorted((LABEL_A, LABEL_B)))
    for split in benchmark.SPLITS:
        assert set(filtered[split][benchmark.LABEL_COLUMN]) == set(labels)
        assert report[split]["eligible_label_counts"] == {
            LABEL_A: 1 if split != "train" else 2,
            LABEL_B: 1 if split != "train" else 2,
        }
    assert report["train"]["excluded_non_diagnosed_rows"] == 1
    assert report["train"]["excluded_shared_label_rows"] == 1
    assert report["train"]["excluded_total_rows"] == 2
    assert report["train"]["excluded_shared_label_counts"] == {TRAIN_ONLY: 1}
    assert report["validation"]["excluded_shared_label_counts"] == {VALIDATION_ONLY: 1}
    assert report["test_unseen_questions"]["excluded_shared_label_counts"] == {TEST_ONLY: 1}


def test_labels_present_in_only_one_split_are_excluded_from_all_splits():
    filtered, labels, report = benchmark.prepare_evaluation_splits(split_fixture())

    assert TRAIN_ONLY not in labels
    assert VALIDATION_ONLY not in labels
    assert TEST_ONLY not in labels
    assert all(TRAIN_ONLY not in set(f[benchmark.LABEL_COLUMN]) for f in filtered.values())
    assert report["train"]["excluded_shared_labels"] == [TRAIN_ONLY]
    assert report["validation"]["excluded_shared_labels"] == [VALIDATION_ONLY]
    assert report["test_unseen_questions"]["excluded_shared_labels"] == [TEST_ONLY]


def test_existing_diagnosis_labels_are_members_of_the_canonical_taxonomy():
    filtered, labels, _ = benchmark.prepare_evaluation_splits(split_fixture())

    assert set(labels) <= benchmark.load_canonical_labels()
    assert all(set(frame[benchmark.LABEL_COLUMN]) <= benchmark.load_canonical_labels()
               for frame in filtered.values())


def test_unknown_label_is_rejected_even_when_shared_by_all_splits():
    splits = split_fixture()
    for frame in splits.values():
        frame.loc[frame[benchmark.LABEL_COLUMN].eq(LABEL_A), benchmark.LABEL_COLUMN] = "NOT_IN_TAXONOMY"

    with pytest.raises(ValueError, match="unknown or placeholder.*NOT_IN_TAXONOMY"):
        benchmark.prepare_evaluation_splits(splits)


@pytest.mark.parametrize("placeholder", ["unknown", "TBD", "placeholder", "nan"])
def test_placeholder_labels_are_rejected(placeholder):
    splits = split_fixture()
    for frame in splits.values():
        frame.loc[frame[benchmark.LABEL_COLUMN].eq(LABEL_A), benchmark.LABEL_COLUMN] = placeholder

    with pytest.raises(ValueError, match="unknown or placeholder") as error:
        benchmark.prepare_evaluation_splits(splits)
    assert placeholder in str(error.value)


def test_missing_input_columns_are_reported_clearly():
    splits = split_fixture()
    del splits["validation"]["input_question_concept_answer"]
    with pytest.raises(ValueError, match="validation is missing required columns.*input_question_concept_answer"):
        benchmark.prepare_evaluation_splits(splits)


def test_empty_context_on_a_diagnosed_response_is_not_silently_dropped():
    splits = split_fixture()
    splits["train"].loc[0, "input_question_answer"] = ""
    with pytest.raises(ValueError, match=r"train\.input_question_answer has 1 empty values"):
        benchmark.prepare_evaluation_splits(splits)


def test_missing_core_required_column_is_reported():
    splits = split_fixture()
    del splits["test_unseen_questions"]["question_id"]
    with pytest.raises(ValueError, match="test_unseen_questions is missing required columns.*question_id"):
        benchmark.prepare_evaluation_splits(splits)


def test_missing_student_answer_column_is_reported():
    splits = split_fixture()
    del splits["train"]["student_answer"]
    with pytest.raises(ValueError, match="train is missing required columns.*student_answer"):
        benchmark.prepare_evaluation_splits(splits)


def test_empty_student_answer_is_rejected():
    splits = split_fixture()
    splits["validation"].loc[0, "student_answer"] = "  "
    with pytest.raises(ValueError, match=r"validation\.student_answer has 1 empty values"):
        benchmark.prepare_evaluation_splits(splits)


def test_mismatched_answer_only_input_is_rejected():
    splits = split_fixture()
    splits["test_unseen_questions"].loc[0, "input_answer_only"] = "different answer text"
    with pytest.raises(ValueError, match=r"test_unseen_questions\.input_answer_only does not match student_answer on 1"):
        benchmark.prepare_evaluation_splits(splits)


def test_insufficient_shared_classes_fails_with_per_split_label_context():
    splits = split_fixture()
    for name, frame in splits.items():
        frame.loc[frame[benchmark.LABEL_COLUMN].eq(LABEL_B), benchmark.LABEL_COLUMN] = LABEL_A
    with pytest.raises(ValueError, match="Need at least 2 labels present.*Per-split candidate labels"):
        benchmark.prepare_evaluation_splits(splits)


def test_shared_label_filter_that_empties_a_split_fails_clearly():
    candidates = {
        "train": pd.DataFrame([row("tr", LABEL_A, "1"), row("tr2", LABEL_B, "2")]),
        "validation": pd.DataFrame([row("va", "OTHER", "3")]),
        "test_unseen_questions": pd.DataFrame([row("te", LABEL_A, "4")]),
    }
    with pytest.raises(ValueError, match="validation is empty after filtering to eligible labels"):
        benchmark.filter_splits_to_labels(candidates, [LABEL_A, LABEL_B])


def test_question_group_overlap_is_rejected_before_label_filtering():
    splits = split_fixture()
    splits["validation"].loc[0, "question_id"] = "tr-a"
    with pytest.raises(ValueError, match="Question-group leakage between train and validation"):
        benchmark.prepare_evaluation_splits(splits)


def test_response_group_overlap_is_rejected_before_label_filtering():
    splits = split_fixture()
    splits["test_unseen_questions"].loc[0, "student_id"] = "tr-1"
    with pytest.raises(ValueError, match="Response-group leakage between train and test_unseen_questions"):
        benchmark.prepare_evaluation_splits(splits)


def test_insufficient_per_class_samples_fails_instead_of_scoring_partial_classes():
    splits = split_fixture()
    splits["validation"] = splits["validation"].iloc[:2].copy()
    with pytest.raises(ValueError, match="validation has insufficient eligible samples"):
        benchmark.prepare_evaluation_splits(splits, min_evaluation_per_class=2)


def test_dl_label_encoding_is_stable_and_rejects_unexpected_labels():
    labels = ("A", "B")
    assert benchmark.label_to_id(labels) == {"A": 0, "B": 1}
    assert benchmark.encode_labels(["B", "A", "B"], labels).tolist() == [1, 0, 1]
    assert benchmark.encode_labels(["A", "B"], labels).tolist() == [0, 1]
    assert benchmark.encode_labels(["B", "A"], labels).tolist() == [1, 0]
    with pytest.raises(ValueError, match="outside the shared evaluation set.*EXTRA"):
        benchmark.encode_labels(["EXTRA"], labels)


def test_metrics_use_the_explicit_labels_and_per_class_support():
    result = benchmark.evaluate(
        ["A", "A", "B", "B"], ["A", "B", "B", "B"], ["A", "B"]
    )

    assert result["accuracy"] == pytest.approx(0.75)
    assert result["balanced_accuracy"] == pytest.approx(0.75)
    assert result["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)
    assert result["per_class"]["A"]["support"] == 2
    assert result["per_class"]["B"]["support"] == 2
    assert result["per_class"]["A"]["recall"] == pytest.approx(0.5)


def test_metrics_reject_unexpected_labels_and_missing_class_support():
    with pytest.raises(ValueError, match="outside the evaluation label set"):
        benchmark.evaluate(["A", "EXTRA"], ["A", "A"], ["A", "B"])
    with pytest.raises(ValueError, match=r"missing true samples for eligible labels: \['B'\]"):
        benchmark.evaluate(["A", "A"], ["A", "A"], ["A", "B"])


def test_text_pipeline_fits_vocabulary_on_training_text_only():
    pipeline = benchmark.model_factories()["LinearSVC"]()
    train = ["trainmarker shared token", "trainmarker shared token", "another shared token", "another shared token"]
    labels = [LABEL_A, LABEL_A, LABEL_B, LABEL_B]
    pipeline.fit(train, labels)

    vocabulary = pipeline.named_steps["tfidf"].transformer_list[0][1].vocabulary_
    assert "trainmarker" in vocabulary
    assert "validationmarker" not in vocabulary
    assert "testmarker" not in vocabulary


def test_run_benchmark_refuses_nonempty_output_without_changing_existing_files(tmp_path):
    output_dir = tmp_path / "existing-benchmark"
    output_dir.mkdir()
    existing = output_dir / "context_benchmark.json"
    existing.write_bytes(b"preserve these prior results\x00\xff")
    before = existing.read_bytes()

    with pytest.raises(FileExistsError, match="Benchmark output directory is not empty"):
        benchmark.run_benchmark(data_dir=tmp_path / "missing-input", output_dir=output_dir)

    assert existing.read_bytes() == before
    assert sorted(path.name for path in output_dir.iterdir()) == ["context_benchmark.json"]


def test_concurrent_runs_cannot_reserve_the_same_output_directory(tmp_path):
    output_dir = tmp_path / "shared-benchmark"
    first_has_reservation = Event()
    allow_first_to_finish = Event()

    def first_run():
        with benchmark.reserve_output_directory(output_dir):
            existing = output_dir / "results.csv"
            existing.write_bytes(b"original results")
            first_has_reservation.set()
            assert allow_first_to_finish.wait(timeout=5)

    def second_run():
        assert first_has_reservation.wait(timeout=5)
        with pytest.raises(FileExistsError, match="not empty|already reserved"):
            with benchmark.reserve_output_directory(output_dir):
                pytest.fail("A second run must not enter the reserved output directory")
        allow_first_to_finish.set()

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(first_run)
        second = executor.submit(second_run)
        first.result(timeout=10)
        second.result(timeout=10)

    assert (output_dir / "results.csv").read_bytes() == b"original results"
    assert sorted(path.name for path in output_dir.iterdir()) == ["results.csv"]


def test_separate_processes_cannot_reserve_or_overwrite_the_same_output_directory(tmp_path):
    output_dir = tmp_path / "shared-process-benchmark"
    child_script = r"""
import os
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import benchmark_context_models as benchmark

output_dir = Path(sys.argv[2])
role = sys.argv[3]
print(f"READY:{os.getpid()}:{role}", flush=True)
if sys.stdin.readline().strip() != "start":
    raise SystemExit("parent did not release the start gate")

try:
    with benchmark.reserve_output_directory(output_dir):
        (output_dir / "results.csv").write_bytes(role.encode("ascii"))
        print(f"ACQUIRED:{role}", flush=True)
        if sys.stdin.readline().strip() != "release":
            raise SystemExit("parent did not release the reservation")
except FileExistsError as exc:
    print(f"REJECTED:{role}:{exc}", flush=True)
"""
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    processes = []
    reader = ThreadPoolExecutor(max_workers=2)

    def read_line(process, timeout=15):
        return reader.submit(process.stdout.readline).result(timeout=timeout)

    try:
        for role in ("alpha", "beta"):
            processes.append(subprocess.Popen(
                [sys.executable, "-u", "-c", child_script, str(SCRIPT_DIR), str(output_dir), role],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                env=env,
            ))

        ready = [read_line(process) for process in processes]
        pids = [int(line.split(":")[1]) for line in ready]
        assert len(set(pids)) == 2
        assert {line.rstrip().split(":")[2] for line in ready} == {"alpha", "beta"}

        for process in processes:
            process.stdin.write("start\n")
            process.stdin.flush()
        outcomes = [read_line(process).rstrip() for process in processes]

        acquired = [line for line in outcomes if line.startswith("ACQUIRED:")]
        rejected = [line for line in outcomes if line.startswith("REJECTED:")]
        assert len(acquired) == 1, outcomes
        assert len(rejected) == 1, outcomes

        winner = acquired[0].split(":", 1)[1]
        result_file = output_dir / "results.csv"
        assert result_file.read_bytes() == winner.encode("ascii")

        owner = processes[("alpha", "beta").index(winner)]
        owner.stdin.write("release\n")
        owner.stdin.flush()
        assert owner.wait(timeout=10) == 0
        loser = processes[1 - processes.index(owner)]
        assert loser.wait(timeout=10) == 0
        assert result_file.read_bytes() == winner.encode("ascii")
    finally:
        for process in processes:
            if process.poll() is None:
                try:
                    process.stdin.close()
                except (OSError, ValueError):
                    pass
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream is not None and not stream.closed:
                    stream.close()
        reader.shutdown(wait=True, cancel_futures=True)

