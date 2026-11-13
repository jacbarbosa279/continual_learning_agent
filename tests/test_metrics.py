from continual.metrics import summarize_matrix


def test_no_forgetting_when_accuracy_is_constant():
    matrix = [[0.8], [0.8], [0.8]]
    result = summarize_matrix(matrix)
    assert abs(result["final_average_accuracy"] - 0.8) < 1e-8
    assert abs(result["average_forgetting"]) < 1e-8


def test_forgetting_is_detected():
    matrix = [[0.9, 0.0], [0.6, 0.9], [0.4, 0.8]]
    result = summarize_matrix(matrix)
    assert result["average_forgetting"] > 0.0
