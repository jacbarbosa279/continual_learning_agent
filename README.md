# Continual Learning Agent

A reproducible benchmark comparing three strategies for learning a sequence of tasks:

1. **Sequential learning:** fine-tune on each new task without retaining old data.
2. **EWC:** Elastic Weight Consolidation, using a diagonal empirical Fisher approximation.
3. **Experience Replay:** train on current-task data mixed with a memory of earlier examples.

## Research question

How do parameter regularization and replay of previous examples affect retention when a neural network learns non-stationary tasks sequentially?

## Project structure

```text
continual_learning_agent/
├── config.json
├── requirements.txt
├── run_experiment.py
├── continual/
│   ├── tasks.py
│   ├── model.py
│   ├── methods.py
│   ├── metrics.py
│   ├── plots.py
│   └── report.py
├── tests/
│   └── test_metrics.py
└── outputs/                 # created after running
```

## Architecture overview

```mermaid
flowchart TD
    A[config.json] --> B[run_experiment.py]
    B --> C[build_tasks]
    C --> D[Synthetic task stream]
    B --> E[run_method]
    E --> F[Sequential]
    E --> G[EWC]
    E --> H[Experience Replay]
    F --> I[Shared MLP]
    G --> I
    H --> I
    I --> J[Metrics and forgetting analysis]
    J --> K[CSV + JSON output]
    J --> L[Plots]
    J --> M[Scientific report]
    K --> N[outputs/]
    L --> N
    M --> N
```

The runner reads the benchmark configuration, builds a sequence of synthetic tasks, evaluates each continual-learning strategy, and writes all metrics and plots to the `outputs/` directory.

## Run locally

Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
python run_experiment.py
```

Quick smoke test:

```bash
python run_experiment.py --seeds 11 --output outputs_smoke
```

Run a larger experiment with explicit seeds:

```bash
python run_experiment.py --seeds 11 22 33 44 55 66 77
```

If PyTorch detects a supported CUDA GPU, it will use it automatically; otherwise it uses CPU.

## Run with Docker

Build the image:

```bash
docker build -t continual-learning-agent .
```

The Docker image uses CPU-only PyTorch to keep the image smaller; use a local Python
environment if you need CUDA acceleration.

Run the benchmark in a container and persist the generated results to a local folder:

```bash
docker run --rm -v "${PWD}/outputs:/app/outputs" continual-learning-agent
```

On PowerShell, use equivalent syntax:

```powershell
docker run --rm -v "${PWD}\outputs:/app/outputs" continual-learning-agent
```

The container executes `run_experiment.py` with the default output directory set to `outputs`, so the generated CSV, JSON, plots, and report remain available on the host machine.

## Outputs

- `per_seed_results.csv`: one row per method and random seed.
- `aggregate_results.json`: mean accuracy matrices and summary statistics.
- `accuracy_matrices.png`: retention/forgetting heatmaps.
- `retention_curve.png`: accuracy on all tasks seen so far.
- `forgetting_comparison.png`: mean forgetting with standard deviation.
- `scientific_report.md`: automatically generated report in English.

## Experimental protocol

Each task is a binary classification problem in the same two-dimensional input space. The separating boundary rotates from task to task. The model is evaluated on every task learned so far after each training stage.

The benchmark is task-incremental: task boundaries are known during training, but the model has one shared classifier and does not receive a task-specific output head.

## Important implementation notes

- EWC estimates a diagonal empirical Fisher information matrix after each task and stores parameter snapshots.
- Replay stores a fixed number of examples from each completed task and samples from the accumulated memory.
- The reported forgetting score is the average, over all tasks except the last, of the best post-learning accuracy minus final accuracy.
- The synthetic benchmark is a controlled first experiment, not evidence of performance on real-world datasets.

## Suggested next research extensions

1. Add gradual drift instead of abrupt task boundaries.
2. Compare replay memory budgets (e.g. 25, 50, 100, 200 examples per task).
3. Add a regularization or replay ablation.
4. Replace synthetic tasks with a real sequential benchmark after validating the experimental pipeline.
5. Report confidence intervals and paired statistical comparisons across seeds.
