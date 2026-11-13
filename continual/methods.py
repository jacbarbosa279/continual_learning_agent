"""Training methods: naive sequential learning, EWC, and experience replay."""

import random

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def accuracy(model, x, y, device):
    model.eval()
    with torch.no_grad():
        pred = model(x.to(device)).argmax(dim=1).cpu()
    return float((pred == y.cpu()).float().mean().item())


def _loader(x, y, batch_size, shuffle=True):
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle)


def estimate_fisher(model, x, y, device, max_samples=512):
    """Diagonal empirical Fisher approximation for a completed task."""
    model.eval()
    n = min(len(x), max_samples)
    indices = torch.randperm(len(x))[:n]
    fisher = {
        name: torch.zeros_like(param, device=device)
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    loss_fn = nn.CrossEntropyLoss()

    for idx in indices:
        model.zero_grad(set_to_none=True)
        logits = model(x[idx : idx + 1].to(device))
        loss = loss_fn(logits, y[idx : idx + 1].to(device))
        loss.backward()
        for name, param in model.named_parameters():
            if param.grad is not None:
                fisher[name] += param.grad.detach().pow(2)

    for name in fisher:
        fisher[name] /= float(n)
    return fisher


def train_one_task(model, x, y, config, device, ewc_memory=None):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    loss_fn = nn.CrossEntropyLoss()
    loader = _loader(x, y, config["batch_size"])

    for _ in range(config["epochs"]):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)

            if ewc_memory:
                penalty = torch.zeros((), device=device)
                for old_params, old_fisher in ewc_memory:
                    for name, param in model.named_parameters():
                        penalty = penalty + (
                            old_fisher[name] * (param - old_params[name]).pow(2)
                        ).sum()
                loss = loss + config["ewc_lambda"] * penalty

            loss.backward()
            optimizer.step()


def _sample_memory(x, y, count, seed):
    generator = torch.Generator().manual_seed(int(seed))
    n = min(count, len(x))
    idx = torch.randperm(len(x), generator=generator)[:n]
    return x[idx].clone(), y[idx].clone()


def run_method(method, tasks, config, seed, device):
    torch.manual_seed(seed)
    random.seed(seed)
    model = __import__("continual.model", fromlist=["MLP"]).MLP(
        hidden_dim=config["hidden_dim"]
    ).to(device)

    accuracy_matrix = []
    ewc_memory = []
    replay_x, replay_y = None, None

    for task in tasks:
        x_train, y_train = task["x_train"], task["y_train"]

        if method == "experience_replay" and replay_x is not None:
            replay_count = int(len(x_train) * config["replay_ratio"])
            idx = torch.randint(0, len(replay_x), (replay_count,))
            x_fit = torch.cat([x_train, replay_x[idx]], dim=0)
            y_fit = torch.cat([y_train, replay_y[idx]], dim=0)
        else:
            x_fit, y_fit = x_train, y_train

        train_one_task(
            model,
            x_fit,
            y_fit,
            config,
            device,
            ewc_memory=ewc_memory if method == "ewc" else None,
        )

        if method == "ewc":
            fisher = estimate_fisher(model, x_train, y_train, device)
            params = {
                name: p.detach().clone() for name, p in model.named_parameters()
            }
            ewc_memory.append((params, fisher))

        if method == "experience_replay":
            mem_x, mem_y = _sample_memory(
                x_train,
                y_train,
                config["replay_per_task"],
                seed + task["task_id"],
            )
            replay_x = mem_x if replay_x is None else torch.cat([replay_x, mem_x])
            replay_y = mem_y if replay_y is None else torch.cat([replay_y, mem_y])

        row = [
            accuracy(model, old_task["x_test"], old_task["y_test"], device)
            for old_task in tasks[: task["task_id"] + 1]
        ]

        row.extend([float("nan")] * (len(tasks) - len(row)))
        accuracy_matrix.append(row)

    return accuracy_matrix
