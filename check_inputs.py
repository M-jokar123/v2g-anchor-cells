"""Check the input files in data/ against data/SHA256SUMS.txt."""
import hashlib
import sys
from pathlib import Path

NOT_DISTRIBUTED = {"07_bs_hourly_traffic_profiles.csv"}

data = Path(__file__).resolve().parent / "data"
ok = True
for line in (data / "SHA256SUMS.txt").read_text().splitlines():
    if not line.strip():
        continue
    digest, name = line.split(maxsplit=1)
    path = data / name
    if not path.exists():
        if name in NOT_DISTRIBUTED:
            print(f"NOT INCLUDED  {name} (see data/README.md)")
        else:
            print(f"MISSING       {name}")
            ok = False
        continue
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"{'OK' if found == digest else 'MISMATCH':<13} {name}")
    ok &= found == digest
print("Input files are correct." if ok else "Some input files are missing or different.")
sys.exit(0 if ok else 1)
