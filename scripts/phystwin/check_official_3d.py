"""Compare aggregate wrapper values to PhysTwin's own per-scene CSV output."""

import csv
import json
from pathlib import Path


root = Path("outputs/phystwin")
cases = json.loads((root / "metrics_3d_all.json").read_text())["cases"]
for filename, train_col, test_col, metric in (
    ("final_results.csv", "Train Chamfer Error", "Test Chamfer Error", "chamfer_m"),
    ("final_track.csv", "Train Track Error", "Test Track Error", "track_error_m"),
):
    with (root / "results" / filename).open() as source:
        rows = list(csv.DictReader(source))
    differences = []
    for row in rows:
        case = row["Case Name"]
        differences.append(abs(float(row[train_col]) - cases[case]["train"][metric]))
        differences.append(abs(float(row[test_col]) - cases[case]["test"][metric]))
    assert len(rows) == 22 and max(differences) < 1e-7, filename
    print(f"{filename}: 22 cases, max absolute difference {max(differences)}")
print("PASS: all per-scene 3D values match the repository CSV evaluators")
