import numpy as np
import pytest

from sentiment.neutral import classify, decide, select_weight


def test_weight_changes_label_only():
    p = {0: 0.4, 1: 0.35, 2: 0.25}
    assert classify(p)["label"] == 0
    assert classify(p, 1.25) == {"label": 1, "confidence": 0.35, "probabilities": p}
    assert p[1] == 0.35


def test_weight_uses_smallest_equivalent_factor():
    x = np.array([[0.9, 0.05, 0.05], [0.4, 0.35, 0.25], [0.1, 0.1, 0.8]])
    assert select_weight([0, 1, 2], x) == 1.25
    assert select_weight([0, 1, 2], np.eye(3)) == 1
    assert decide(x, 1) == x.argmax(axis=1).tolist()


def test_preserve_macro_f1():
    # Cùng một phân phối cho ba câu làm đổi cả ba nhãn khi tăng hệ số.
    x = [[0.51, 0.49, 0]] * 3 + [[1, 0, 0]] + [[0, 0, 1]]
    assert select_weight([0, 0, 1, 1, 2], x) == 1


@pytest.mark.parametrize("p", [[0, 0, 0], [0, -1, 2], [1, 0], [np.nan, 0, 1]])
def test_reject_invalid(p):
    with pytest.raises(ValueError):
        decide([p], 1)
