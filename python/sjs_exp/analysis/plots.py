from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def load(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)


def plot_group(df: pd.DataFrame, experiment: str, xcol: str, ycol: str, out: Path) -> None:
    sub = df[df["experiment_id"] == experiment]
    if sub.empty or xcol not in sub.columns:
        return
    plt.figure()
    for alg, g in sub.groupby("algorithm"):
        g = g.sort_values(xcol)
        plt.plot(g[xcol], g[ycol], marker="o", label=alg)
    plt.xlabel(xcol)
    plt.ylabel(ycol)
    plt.title(f"{experiment}: {ycol}")
    plt.legend()
    if xcol in {"N", "t", "alpha_target"}:
        plt.xscale("log")
    if ycol.endswith("Time") or ycol.startswith("mean_"):
        plt.yscale("log")
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out)
    plt.close()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args(argv)
    df = load(args.input)
    for exp, x in [("G1", "N"), ("G2", "t"), ("G3", "alpha_target"), ("G4", "shape_sigma"), ("G5", "d")]:
        for y in ["mean_E2ETime", "mean_CountTime", "mean_SampleTime"]:
            plot_group(df, exp, x, y, args.out_dir / f"{exp}_{y}.png")
    print(f"plots written under {args.out_dir}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
