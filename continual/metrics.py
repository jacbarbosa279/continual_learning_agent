
import numpy as np


def summarize_matrix(matrix):
    """
    Calculates:
    - Final average accuracy
    - Average forgetting
    - Online average accuracy
    """

    n_tasks = len(matrix)

    if n_tasks == 0:
        raise ValueError("Accuracy matrix cannot be empty.")

    # Convert triangular history into a square matrix.
    # NaN represents tasks not learned yet.
    arr = np.full((n_tasks, n_tasks), np.nan)

    for i, row in enumerate(matrix):
        if len(row) < i + 1:
            raise ValueError(
                f"Row {i} must contain at least {i + 1} scores."
            )

        arr[i, :len(row)] = row

    # Final average accuracy
    final_accuracy = np.mean(arr[-1, :])

    # Average forgetting
    forgetting_values = []

    for task_id in range(n_tasks - 1):

        historical_scores = arr[task_id:, task_id]

        historical_scores = historical_scores[
            np.isfinite(historical_scores)
        ]

        best_accuracy = np.max(historical_scores)
        final_task_accuracy = arr[-1, task_id]

        forgetting = best_accuracy - final_task_accuracy

        forgetting_values.append(forgetting)

    average_forgetting = (
        np.mean(forgetting_values)
        if forgetting_values else 0.0
    )

    # Online average accuracy
    stage_accuracies = []

    for stage in range(n_tasks):
        scores = arr[stage, :stage + 1]
        stage_accuracies.append(np.mean(scores))

    online_accuracy = np.mean(stage_accuracies)

    return {
        "final_average_accuracy": float(final_accuracy),
        "average_forgetting": float(average_forgetting),
        "online_average_accuracy": float(online_accuracy)
    }
