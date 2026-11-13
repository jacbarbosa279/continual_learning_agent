from pathlib import Path
from datetime import date


def write_report(results, output_dir, config):
    output_dir = Path(output_dir)
    lines = [
        "# Continual Learning Agent: Experimental Report",
        "",
        f"**Generated:** {date.today().isoformat()}",
        "",
        "## Abstract",
        "",
        "This project studies catastrophic forgetting in a neural classifier trained on a "
        "sequence of non-stationary tasks. It compares sequential fine-tuning, Elastic "
        "Weight Consolidation (EWC), and Experience Replay using repeated runs with "
        "different random seeds.",
        "",
        "## Research question and hypothesis",
        "",
        "**Research question:** How do parameter regularization and rehearsal of past "
        "examples affect knowledge retention when a model learns a sequence of tasks?",
        "",
        "**Hypothesis:** EWC and Experience Replay will retain more performance on earlier "
        "tasks than naive sequential fine-tuning. Replay is expected to be a strong "
        "baseline because it directly exposes the model to examples from earlier tasks.",
        "",
        "## Methodology",
        "",
        f"- Tasks: {config['num_tasks']} binary classification tasks.",
        f"- Training examples per task: {config['train_samples']}.",
        f"- Test examples per task: {config['test_samples']}.",
        f"- Epochs per task: {config['epochs']}.",
        f"- Random seeds: {', '.join(map(str, config['seeds']))}.",
        "- Model: two-hidden-layer multilayer perceptron.",
        "- Sequential baseline: train on the current task only.",
        "- EWC: diagonal empirical Fisher penalty for parameters important to previous tasks.",
        "- Experience Replay: mix current examples with a memory of earlier-task examples.",
        "",
        "The synthetic tasks share a two-dimensional input space and use task-specific "
        "rotating decision boundaries. This controlled setup makes task interference "
        "observable without external dataset downloads.",
        "",
        "## Metrics",
        "",
        "- **Final average accuracy:** mean final test accuracy over all tasks.",
        "- **Average forgetting:** for each earlier task, the best accuracy observed after "
        "learning it minus its final accuracy; averaged across earlier tasks.",
        "- **Online average accuracy:** mean accuracy over tasks seen at each training stage.",
        "",
        "## Results",
        "",
        "| Method | Final average accuracy (mean ± SD) | Average forgetting (mean ± SD) | Online accuracy (mean ± SD) |",
        "|---|---:|---:|---:|"
    ]
    for method, data in results.items():
        m, s = data["summary_mean"], data["summary_std"]
        lines.append(
            f"| {method} | {m['final_average_accuracy']:.3f} ± {s['final_average_accuracy']:.3f} "
            f"| {m['average_forgetting']:.3f} ± {s['average_forgetting']:.3f} "
            f"| {m['online_average_accuracy']:.3f} ± {s['online_average_accuracy']:.3f} |"
        )
    lines += [
        "",
        "Figures are saved as `accuracy_matrices.png`, `retention_curve.png`, and "
        "`forgetting_comparison.png` in the output directory.",
        "",
        "## Interpretation",
        "",
        "Compare both final average accuracy and average forgetting. A method can improve "
        "retention while slightly reducing performance on the newest task; therefore, no "
        "single metric should be interpreted in isolation. The accuracy matrices show "
        "which tasks are most affected by interference.",
        "",
        "## Limitations",
        "",
        "1. The tasks are synthetic and substantially simpler than real-world continual-learning problems.",
        "2. The task sequence is known and fixed; this is not a fully online task-boundary detection problem.",
        "3. EWC uses a diagonal Fisher approximation, which ignores parameter correlations.",
        "4. Replay uses a fixed-size per-task memory and does not study privacy or memory-compression constraints.",
        "5. Hyperparameters are configured rather than exhaustively optimized; conclusions are limited to this benchmark.",
        "6. Results are empirical and do not establish that one method is universally superior.",
        "",
        "## Reproducibility",
        "",
        "Install dependencies with `pip install -r requirements.txt`, then run "
        "`python run_experiment.py`. The configuration and random seeds are stored in "
        "`config.json`; raw per-seed results are written to CSV.",
        "",
        "## Conclusion",
        "",
        "This benchmark provides a reproducible starting point for studying retention and "
        "catastrophic forgetting. A natural next step is to increase task complexity, "
        "introduce gradual distribution drift, and test memory-budget and compute-budget "
        "trade-offs."
    ]
    (output_dir / "scientific_report.md").write_text("\n".join(lines), encoding="utf-8")
