#!/usr/bin/env python3
"""Plot real-Gym online AIF learning curves from task verify JSON files."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VERIFY = [
    path
    for path in sorted(ROOT.glob("runs/*_gym_online_ops/*_online_ops.verify.json"))
    if re.search(r"_h[0-9]+_online_ops\.verify\.json$", path.name) is None
]


def load_run(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="ascii"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("verify_json", nargs="*", type=Path, default=DEFAULT_VERIFY)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "real_gym_learning.png")
    args = parser.parse_args()

    if not args.verify_json:
        raise SystemExit("no verify JSON files found")

    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "runs" / ".matplotlib"))
    import matplotlib.pyplot as plt

    runs = [load_run(path) for path in args.verify_json]
    runs.sort(key=lambda item: str(item["task"]))

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), constrained_layout=True)
    ax_train, ax_eval = axes

    for run in runs:
        task = str(run["task"]).replace("_gym", "")
        history = list(run.get("history", []))
        eval_history = list(run.get("eval_history", []))

        if history:
            xs = [int(row["episode"]) for row in history]
            ys = [float(row["return"]) for row in history]
            ax_train.plot(xs, ys, linewidth=1.5, label=task)

        if eval_history:
            xs = [int(row["episode"]) for row in eval_history]
            ys = [float(row["mean_return"]) for row in eval_history]
            ax_eval.plot(xs, ys, marker="o", linewidth=1.5, markersize=3, label=task)

    ax_train.set_title("Live training episodes")
    ax_train.set_xlabel("episode")
    ax_train.set_ylabel("return")
    ax_train.grid(True, alpha=0.25)
    ax_train.legend(fontsize=8, ncol=2)

    ax_eval.set_title("Periodic evaluation")
    ax_eval.set_xlabel("episode")
    ax_eval.set_ylabel("mean return")
    ax_eval.grid(True, alpha=0.25)
    ax_eval.legend(fontsize=8, ncol=2)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
