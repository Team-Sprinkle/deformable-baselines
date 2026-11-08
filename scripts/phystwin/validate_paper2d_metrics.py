#!/usr/bin/env python3
"""Validate that the official evaluator wrote all 22 finite scene rows."""
import math
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit("Usage: validate_paper2d_metrics.py OUTPUT_DYNAMIC_TXT")
path = Path(sys.argv[1])
if not path.is_file():
    raise SystemExit(f"Missing metrics: {path}")
lines = path.read_text().splitlines()
rows = [line for line in lines if line.count("|") == 8 and not line.startswith(("Scene", "OVERALL"))]
if len(rows) != 22:
    raise SystemExit(f"Expected 22 scene metric rows, got {len(rows)}")
for line in rows:
    fields = [part.strip() for part in line.split("|")]
    if not all(math.isfinite(float(value)) for value in fields[1:]):
        raise SystemExit(f"Non-finite scene metric: {line}")
overall = [line for line in lines if line.startswith("OVERALL") and line.count("|") == 8]
if len(overall) != 1:
    raise SystemExit("Expected one overall metric row")
print(f"PASS: {len(rows)} finite scene metric rows in {path}")
