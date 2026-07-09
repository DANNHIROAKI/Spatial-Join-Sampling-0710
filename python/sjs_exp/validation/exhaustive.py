from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run brute-force counts for all datasets in a plan and compare against raw rows.")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--build-dir", type=Path, default=repo_root() / "build")
    args = p.parse_args(argv)
    plan_rows = [json.loads(line) for line in args.plan.read_text().splitlines() if line.strip()]
    raw_rows = [json.loads(line) for line in args.raw.read_text().splitlines() if line.strip()]
    datasets = sorted({r["dataset_path"] for r in plan_rows})
    brute = {}
    for ds in datasets:
        proc = subprocess.run([str(args.build_dir / "bin" / "brute_force_join"), "--dataset", ds], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        brute[ds] = json.loads(proc.stdout.strip().splitlines()[-1])
    out = []
    for r in raw_rows:
        rr = dict(r)
        b = brute.get(r.get("dataset_path"))
        if b and r.get("status") == "OK" and int(r.get("W", -1)) != int(b["W"]):
            rr["status_final"] = "COUNT-MISMATCH"
        else:
            rr["status_final"] = r.get("status")
        if b:
            rr["W_materialized"] = b["W"]
            rr["join_checksum"] = b["join_checksum"]
        out.append(rr)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    print(f"wrote {len(out)} rows")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
