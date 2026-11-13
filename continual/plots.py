from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def save_plots(results, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    methods = list(results.keys())
    fig, axes = plt.subplots(1, len(methods), figsize=(5 * len(methods), 4))
    if len(methods) == 1:
        axes = [axes]
    for ax, method in zip(axes, methods):
        matrix = np.asarray(results[method]["mean_matrix"])
        im = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis")
        ax.set_title(method.replace("_", " ").title())
        ax.set_xlabel("Evaluated task")
        ax.set_ylabel("Training stage")
        ax.set_xticks(range(matrix.shape[1]))
        ax.set_yticks(range(matrix.shape[0]))
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Continual-learning accuracy matrices (mean across seeds)")
    fig.tight_layout()
    fig.savefig(output_dir / "accuracy_matrices.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for method in methods:
        matrix = np.asarray(results[method]["mean_matrix"])
        # Mean accuracy on all tasks seen at each stage.
        curve = [matrix[i, :i+1].mean() for i in range(matrix.shape[0])]
        ax.plot(range(1, len(curve)+1), curve, marker="o", label=method)
    ax.set_xlabel("Training stage")
    ax.set_ylabel("Mean accuracy on tasks seen so far")
    ax.set_ylim(0, 1)
    ax.set_title("Retention during sequential learning")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "retention_curve.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    names = methods
    vals = [results[m]["summary_mean"]["average_forgetting"] for m in names]
    errs = [results[m]["summary_std"]["average_forgetting"] for m in names]
    ax.bar(names, vals, yerr=errs, capsize=5)
    ax.set_ylabel("Average forgetting (lower is better)")
    ax.set_title("Average forgetting across random seeds")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "forgetting_comparison.png", dpi=180)
    plt.close(fig)
