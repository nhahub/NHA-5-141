import json
from pathlib import Path
import pandas as pd

BASE = Path('.')
CONTRACTS_PATH = BASE / 'data' / 'processed' / 'evidence_contracts_candidate_v0_1.json'
TAXONOMY_PATH = BASE / 'data' / 'processed' / 'misconceptions.csv'
CASES_PATH = BASE / 'data' / 'processed' / 'evidence_contract_test_cases_candidate_v0_1.json'

with CONTRACTS_PATH.open(encoding='utf-8') as f:
    contract_data = json.load(f)
with CASES_PATH.open(encoding='utf-8') as f:
    case_data = json.load(f)
taxonomy = pd.read_csv(TAXONOMY_PATH, dtype=str, keep_default_na=False)

contracts = {x['misconception_id']: x for x in contract_data['contracts']}
tax_rows = {x['misconception_id']: x for x in taxonomy.to_dict('records')}
cases = case_data['cases']
errors = []

if len(contracts) != 12:
    errors.append(f'Expected 12 contracts, found {len(contracts)}')
if len(cases) != 60:
    errors.append(f'Expected 60 test cases, found {len(cases)}')
if len({x['case_id'] for x in cases}) != len(cases):
    errors.append('Duplicate case_id values found')

expected_by_source = {
    'negative_examples': ('misconception_present', 'accept_candidate'),
    'positive_examples': ('misconception_absent', 'reject_candidate'),
    'borderline_cases': ('borderline', 'abstain'),
}
counts = {'accept_candidate': 0, 'reject_candidate': 0, 'abstain': 0}
per_id = {}

for case in cases:
    mid = case['misconception_id']
    contract = contracts.get(mid)
    source = tax_rows.get(mid)
    if contract is None or source is None:
        errors.append(f"{case['case_id']}: unknown misconception_id {mid}")
        continue
    if case['concept_id'] != contract['concept_id'] or case['concept_id'] != source['concept_id']:
        errors.append(f"{case['case_id']}: concept_id mismatch")
    if case['sme_status'] != source['review_status']:
        errors.append(f"{case['case_id']}: SME review status mismatch")
    source_field = case['source_field']
    if source_field not in expected_by_source:
        errors.append(f"{case['case_id']}: unexpected source_field {source_field}")
        continue
    expected_type, expected_outcome = expected_by_source[source_field]
    if case['case_type'] != expected_type or case['expected_outcome'] != expected_outcome:
        errors.append(f"{case['case_id']}: label polarity mismatch for {source_field}")
    try:
        source_examples = json.loads(source[source_field])
    except Exception:
        errors.append(f"{case['case_id']}: source examples are not valid JSON")
        continue
    idx = case['source_example_index'] - 1
    if idx < 0 or idx >= len(source_examples) or case['student_answer'] != source_examples[idx]:
        errors.append(f"{case['case_id']}: answer does not exactly match source example")
    counts[case['expected_outcome']] = counts.get(case['expected_outcome'], 0) + 1
    per_id[mid] = per_id.get(mid, 0) + 1

if set(per_id) != set(contracts):
    errors.append('Case coverage does not include exactly the contract IDs')
if any(n != 5 for n in per_id.values()):
    errors.append(f'Expected 5 cases per ID; found {per_id}')
if counts != {'accept_candidate': 24, 'reject_candidate': 24, 'abstain': 12}:
    errors.append(f'Unexpected outcome counts: {counts}')

print('========== EVIDENCE CONTRACT CASE FIXTURE CHECK ==========')
print('Contracts:', len(contracts))
print('Test cases:', len(cases))
print('Per-ID coverage:', '5 each' if len(per_id) == 12 and all(v == 5 for v in per_id.values()) else per_id)
print('Expected outcomes:', counts)
if errors:
    print('\nVALIDATION FAILED')
    for e in errors:
        print('-', e)
    raise SystemExit(1)
print('\nVALIDATION PASSED')
print('All cases map exactly to source taxonomy examples and contract concepts.')
print('NOTE: This validates fixture integrity, not Gemini semantic accuracy.')
