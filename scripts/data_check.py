"""`make data-check`: validate ETTh1, splits, Embargo, windows, scaler and record snapshot fields."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.fs import read_json
from evaluator.data import validate_data_and_build_windows
from scripts._common import archive_dir, load_cfg


def main() -> int:
    cfg = load_cfg()
    snap_path = archive_dir(cfg) / "experiment_snapshot.json"
    snap = read_json(snap_path, default={}) or {}
    if snap.get("frozen"):
        print("snapshot is frozen; data-check refuses to modify the snapshot after formal run start")
        return 1
    artifacts = validate_data_and_build_windows(cfg)
    print("DATA CHECK PASSED")
    print(f"data sha256={artifacts.data_info['sha256']} total_rows={artifacts.data_info['total_rows_in_file']} used={artifacts.data_info['rows_used']}")
    print(f"scaler fit range={cfg.scaler.fit_range} mean={[round(float(x), 4) for x in artifacts.scaler.mean_]}")
    print(f"scaler scale={[round(float(x), 4) for x in artifacts.scaler.scale_]}")
    for name, arr in artifacts.windows.items():
        print(f"split {name}: windows={len(arr)} first_t={int(arr[0])} last_t={int(arr[-1])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
