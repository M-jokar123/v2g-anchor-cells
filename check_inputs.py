"""Check authorized V4.6 input files against the reference run (standard library only)."""
import argparse, csv, hashlib
from pathlib import Path
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--data-dir', default='data', type=Path)
a = p.parse_args()
reference = Path(__file__).resolve().parent / 'results/input_file_checksums.csv'
fail = 0
with reference.open(newline='', encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        path = a.data_dir / r['filename']
        ok = path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == r['sha256']
        print(('MATCH' if ok else 'MISSING OR DIFFERENT'), r['filename'])
        fail += not ok
print('Exact input fingerprint match' if not fail else 'Input set differs from reference; exact reproduction not verified.')
raise SystemExit(1 if fail else 0)
