import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from continual.methods import run_method
from continual.metrics import summarize_matrix
from continual.plots import save_plots
from continual.report import write_report
from continual.tasks import build_tasks

METHODS = ["sequential", "ewc", "experience_replay"]


def main():
    parser = argparse.ArgumentParser(
        description="Run the continual-learning benchmark."
    )
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="*",
        default=None,
        help="Optional override, e.g. --seeds 1 2 3",
    )
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.seeds:
        config["seeds"] = args.seeds

    output_dir = Path(args.output or config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Seeds: {config['seeds']}")

    all_results = {method: [] for method in METHODS}
    rows = []

    for seed in config["seeds"]:
        print(f"\n=== Seed {seed} ===")
        tasks = build_tasks(
            config["num_tasks"],
            config["train_samples"],
            config["test_samples"],
            seed,
        )
        for method in METHODS:
            print(f"Training {method} ...")
            matrix = run_method(method, tasks, config, seed, device)
            summary = summarize_matrix(matrix)
            all_results[method].append(matrix)
            rows.append({"seed": seed, "method": method, **summary})
            print("  " + ", ".join(f"{k}={v:.3f}" for k, v in summary.items()))

    aggregate = {}
    for method, matrices in all_results.items():
        arr = np.asarray(matrices, dtype=float)
        summaries = [summarize_matrix(m) for m in matrices]
        keys = summaries[0].keys()
        summary_mean = {
            k: float(np.mean([s[k] for s in summaries])) for k in keys
        }
        summary_std = {
            k: (
                float(np.std([s[k] for s in summaries], ddof=1))
                if len(summaries) > 1
                else 0.0
            )
            for k in keys
        }
        aggregate[method] = {
            "mean_matrix": np.nanmean(arr, axis=0).tolist(),
            "std_matrix": (
                np.nanstd(arr, axis=0, ddof=1).tolist()
                if len(arr) > 1
                else np.zeros_like(arr[0]).tolist()
            ),
            "summary_mean": summary_mean,
            "summary_std": summary_std,
        }

    pd.DataFrame(rows).to_csv(output_dir / "per_seed_results.csv", index=False)
    (output_dir / "aggregate_results.json").write_text(
        json.dumps(aggregate, indent=2),
        encoding="utf-8",
    )
    save_plots(aggregate, output_dir)
    write_report(aggregate, output_dir, config)
    print(f"\nCompleted. Results saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
