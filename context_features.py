"""Shared, versionable input construction for question-aware diagnosis.

Only fields present in the active dataset are used. Previous-attempt features are
intentionally omitted until a reviewed interaction-history dataset is available.
"""
import pandas as pd


def _text(value):
    """Normalize scalar missing values without turning NaN into the token 'nan'."""
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def compose_contextual_text(
    answer, question="", concept="", *, include_question=True, include_concept=True
):
    """Serialize selected fields with stable boundaries for ablation experiments."""
    fields = []
    if include_concept:
        fields.append(("concept", _text(concept)))
    if include_question:
        fields.append(("question", _text(question)))
    fields.append(("student answer", _text(answer)))
    return " ".join(f"{name}: {value}" for name, value in fields)


def contextual_inputs(frame, *, include_question=True, include_concept=True):
    """Build inputs in row order; reject missing selected fields instead of hiding them."""
    required = {"student_answer"}
    if include_question:
        required.add("question")
    if include_concept:
        required.add("concept")
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"diagnosis data is missing fields required by this input: {sorted(missing)}")
    empty = frame[list(required)].apply(
        lambda col: col.map(lambda value: not _text(value))
    ).any().any()
    if empty:
        raise ValueError(
            "diagnosis input requires non-empty values for every selected field "
            f"({', '.join(sorted(required))})"
        )
    return [
        compose_contextual_text(
            row.student_answer,
            getattr(row, "question", ""),
            getattr(row, "concept", ""),
            include_question=include_question,
            include_concept=include_concept,
        )
        for row in frame.itertuples(index=False)
    ]
