"""Reproduce focused regression checks for the corrected experiment."""
from itertools import product
import json

import numpy as np
from sklearn.model_selection import StratifiedKFold

from .benchmark import (CONFIG, DATASETS, Features, Knapsack, data, encode, exact_solution,
                        relevance, search)


def check_knapsack():
    w = np.array([10, 10])
    p = np.array([10, 10])
    capacity = 19
    optimum, mask = exact_solution(w, p, capacity)
    assert optimum == 10 and w @ mask <= capacity
    masks = [np.asarray(m) for m in product([0, 1], repeat=2)]
    density = max(p / w) + 1
    penalty = [p @ m - density * max(0, w @ m - capacity) for m in masks]
    assert max(penalty) == 18 and w @ masks[int(np.argmax(penalty))] > capacity
    evaluator = Knapsack("strongly_correlated", 50, 11, 2, True)
    evaluator.weights, evaluator.profits, evaluator.capacity = w, p, capacity
    assert evaluator.evaluate(masks[-1]) == -1
    assert evaluator.evaluate(mask) == optimum and np.array_equal(evaluator.best, mask)


def check_feature():
    checks = []
    for name in DATASETS:
        X, y = data(name)
        a, b = next(StratifiedKFold(5, shuffle=True, random_state=51000).split(X, y))
        X2, y2 = X.copy(), y.copy()
        X2[b] = 10000
        y2[b] = (y2[b]+1) % len(np.unique(y))
        original = Features(X[a], y[a], 27000, 35, True)
        altered = Features(X2[a], y2[a], 27000, 35, True)
        m1, v1 = search(original, "DCA", CONFIG["DCA"][0], 42000, 12)
        m2, v2 = search(altered, "DCA", CONFIG["DCA"][0], 42000, 12)
        assert encode(m1) == encode(m2) and v1 == v2
        assert original.fits == altered.fits
        labels = np.unique(y[a])
        remapped = labels[::-1][y[a]]
        assert np.allclose(relevance(X[a],y[a]), relevance(X[a],remapped))
        checks.append({"dataset":name,"outer_perturbation_preserves_selection":True,
                       "label_permutation_preserves_relevance":True})
    return checks


if __name__ == "__main__":
    check_knapsack()
    print(json.dumps({"density_penalty_counterexample":True,
                      "feasibility_first_counterexample_corrected":True,
                      "nested_validation":check_feature()},indent=2))
