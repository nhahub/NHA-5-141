# Adaptive Learning Progression Engine v0.3.3

## What it does
Routes an existing follow-up assessment decision to a proposed next learning state. It does not score raw text or load a model.

## AI draft mode
All next-step proposals are held pending reviewer confirmation. Do not serve `student_next_step_queue_draft.csv` to a learner until reviewed.

## Human-reviewed mode
If the source evaluation was run with `--assessment-mode human_reviewed`, routes are marked ready after the recorded reviewer decision.

## Safety rules
No automatic mastery. One correct follow-up leads to a transfer check only. Original session records and model/data artifacts are never overwritten.
