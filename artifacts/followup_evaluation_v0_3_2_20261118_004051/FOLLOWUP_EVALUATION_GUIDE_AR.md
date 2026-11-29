# Follow-up Evaluation Engine v0.3.2

## AI draft mode
The default `ai_draft` mode validates preliminary AI-assisted assessment rows and generates a reviewer confirmation queue. It does not advance live session state or award mastery.

## Human-reviewed mode
To apply a reviewer decision, edit a copy of `reviewer_confirmation_queue.csv`, fill `reviewer_decision`, `reviewer_score` (earned/possible), `reviewer_id`, and `reviewed_at`, then rerun with `--assessment-mode human_reviewed --assessment-csv <edited_csv>`. `reviewer_decision` must be one of: correct, partially_correct, incorrect, insufficient_evidence, needs_human_review.

Even in human-reviewed mode this engine does not automatically award mastery. It records a recommended next learning state only.
