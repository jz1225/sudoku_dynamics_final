from pathlib import Path
import json
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
rows = []
for target in sorted((root / 'regenerated/main').glob('puzzle_*')):
    if not (target / 'verified.json').exists():
        continue
    original = pd.read_csv(root / 'sudoku_main_200/sudoku_200/results/main' / target.name / 'metrics.csv')
    regenerated = pd.read_csv(target / 'metrics.csv')
    assert len(original) == len(regenerated) == 100
    assert original.iteration.equals(regenerated.iteration)
    for column in ['r_map', 'r_step', 'eta_applied', 'margin_mean', 'margin_min', 'blank_accuracy']:
        a, b = original[column].to_numpy(), regenerated[column].to_numpy()
        assert np.isfinite(b).all()
        rows.append(dict(folder=target.name, metric=column,
                         max_absolute_difference=float(np.max(np.abs(a-b))),
                         matches_at_rtol_2e5_atol_1e7=bool(np.allclose(a,b,rtol=2e-5,atol=1e-7))))
    rows.append(dict(folder=target.name, metric='valid', max_absolute_difference=int((original.valid != regenerated.valid).any()), matches_at_rtol_2e5_atol_1e7=original.valid.equals(regenerated.valid)))
result = pd.DataFrame(rows)
result.to_csv(root / 'trajectory_comparison.csv', index=False)
print(result.to_string(index=False))
