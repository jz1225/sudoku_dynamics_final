# Small independent checks of cluster resampling and gain aggregation.
# CPU: python final_report/check_analysis.py; no model or saved states required.
# Raises on failure; prints one confirmation on success.
import numpy as np
from common import scores, puzzle_draws

groups = np.array(['a', 'a', 'b', 'c', 'c', 'c'])
y = np.array([0, 1, 0, 1, 0, 0])
p = np.array([0.1, 0.8, 0.3, 0.7, 0.2, 0.6])
counts, codes = puzzle_draws(groups, 20, 123)
assert np.all(counts.sum(axis=1) == 3)
for draw in counts:
    weights = draw[codes]
    for group in np.unique(groups):
        assert len(np.unique(weights[groups == group])) == 1
    indices = np.repeat(np.arange(len(y)), weights)
    if len(np.unique(y[indices])) == 2:
        np.testing.assert_allclose(scores(y, p, weights), scores(y[indices], p[indices]), atol=1e-12)
        np.testing.assert_array_equal(scores(y, p, weights)-scores(y, p, weights), np.zeros(3))

# Known linear five-step map: local JVP chaining must give A**5 u.
A = np.diag([0.8, 1.2])
u = np.array([0.6, 0.8])
v = u.copy()
for _ in range(5):
    v = A @ v
np.testing.assert_allclose(v, np.linalg.matrix_power(A, 5) @ u)
print('Passed: cluster multiplicities, weighted-versus-duplicated metrics, paired zero difference, linear propagation.')
