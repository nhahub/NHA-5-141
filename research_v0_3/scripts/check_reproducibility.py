from __future__ import annotations
import argparse, hashlib, json, tempfile
from pathlib import Path
from datetime import datetime, timezone
from v3_pipeline import generate_dataset, DEFAULT_SEED


def sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser(description='Rebuild the dataset with the same seed and compare generated data files.')
    ap.add_argument('--root',type=Path,required=True,help='Dataset root to compare against')
    ap.add_argument('--seed',type=int,default=DEFAULT_SEED)
    args=ap.parse_args(); root=args.root.resolve()
    if not (root/'data').exists(): raise SystemExit(f'No data directory under {root}')
    with tempfile.TemporaryDirectory(prefix='adaptive_tutor_repro_',dir=str(root.parent)) as tmp:
        regen=Path(tmp)/'rebuild'
        generate_dataset(args.seed,regen)
        left={str(p.relative_to(root)):sha(p) for p in (root/'data').rglob('*') if p.is_file()}
        right={str(p.relative_to(regen)):sha(p) for p in (regen/'data').rglob('*') if p.is_file()}
        missing=sorted(set(left)-set(right)); extra=sorted(set(right)-set(left))
        changed=sorted(k for k in set(left)&set(right) if left[k]!=right[k])
        passed=not missing and not extra and not changed
        report={
          'audit':'check_reproducibility','dataset_version':'0.3.0','status':'PASS' if passed else 'FAIL',
          'checked_at_utc':datetime.now(timezone.utc).isoformat(),'seed':args.seed,
          'checks':{'same_data_file_set':not missing and not extra,'all_generated_data_hashes_identical':not changed},
          'details':{'files_compared':len(set(left)&set(right)),'missing_in_rebuild':missing,'extra_in_rebuild':extra,'changed_files':changed,
                     'scope':'All files under data/; generated_at_utc in reports is intentionally excluded.'}}
        out=root/'reports'/'reproducibility_report.json'; out.parent.mkdir(parents=True,exist_ok=True)
        out.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
        print(json.dumps(report,indent=2,ensure_ascii=False))
        if not passed: raise SystemExit(1)

if __name__=='__main__': main()
