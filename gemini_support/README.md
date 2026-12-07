# Gemini integration source

`core/gemini_service_semantic_validation_candidate_v0_4_3.py` was contributed
with the companion project. It is an experimental Gemini
semantic assessor; its confidence is not calibrated, and its misconception
outputs remain candidates pending human/SME review. Its evidence contracts and
source dataset are drafts and synthetic research material. The root app invokes
it only from the separate Gemini Research Lab, never as a replacement for the
active LinearSVC decision or mastery evidence.
