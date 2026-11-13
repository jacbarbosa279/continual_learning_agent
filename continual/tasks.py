"""Synthetic non-stationary classification tasks for continual-learning experiments."""
import math
import torch


def make_task(task_id, n_samples, seed, noise=0.08):
    """Create a binary classification task with a task-specific decision boundary.

    Every task uses the same 2-D input space, but its separating hyperplane rotates.
    This creates controlled task interference and makes forgetting measurable.
    """
    generator = torch.Generator().manual_seed(int(seed) + 1009 * int(task_id))
    x = 2.0 * torch.rand((n_samples, 2), generator=generator) - 1.0
    angle = (math.pi * task_id) / 5.0
    normal = torch.tensor([math.cos(angle), math.sin(angle)], dtype=torch.float32)
    score = x @ normal
    noisy_score = score + noise * torch.randn(score.shape, generator=generator)
    y = (noisy_score > 0).long()
    return x.float(), y


def build_tasks(num_tasks, train_samples, test_samples, seed):
    tasks = []
    for task_id in range(num_tasks):
        x_train, y_train = make_task(task_id, train_samples, seed + 17, noise=0.08)
        x_test, y_test = make_task(task_id, test_samples, seed + 7919, noise=0.08)
        tasks.append({
            "task_id": task_id,
            "x_train": x_train, "y_train": y_train,
            "x_test": x_test, "y_test": y_test
        })
    return tasks
