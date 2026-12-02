# Quantify added predictive value and run six predefined feature comparisons.
# CPU script: python final_report/analyze.py; reads committed prediction CSVs.
# Outputs: bootstrap intervals, ablations, split checks, and a fixed GPU-check subset.
import json
import platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from common import DATA, TABLES, METRICS, scores, puzzle_draws

examples = pd.read_csv(DATA / 'sensitivity/heldout_predictions.csv', dtype={'puzzle_id': str})
sensitivity = pd.read_csv(DATA / 'sensitivity/sensitivity_features.csv', dtype={'puzzle_id': str})
assert len(examples) == 1432 and examples.puzzle_id.nunique() == 196
assert examples.solved_next5.sum() == 148
assert not examples.duplicated(['puzzle_id', 'k']).any()
assert examples.groupby('puzzle_id').fold.nunique().eq(1).all()
assert examples.k.between(5, 95).all()
assert examples[['V_row', 'V_col', 'V_box', 'V_digit', 'V_clue']].sum(axis=1).gt(0).all()
y = examples.solved_next5.to_numpy()

trajectory = ['k', 'r_map', 'r_map_recent_mean', 'r_map_recent_change', 'eta_applied']
output = ['margin_min', 'margin_mean', 'V_row', 'V_col', 'V_box', 'V_digit', 'V_clue']
# Preserve the original ordering for exact comparison with saved probabilities.
baseline = ['k', 'r_map', 'r_map_recent_mean', 'r_map_recent_change', *output, 'eta_applied']
gains = ['log_G_fwd_median', 'log_G_fwd_max_sampled', 'log_G_bwd']
feature_sets = {'Constant': [], 'Sensitivity only': gains, 'Trajectory': trajectory, 'Trajectory + sensitivity': trajectory + gains, 'Baseline': baseline, 'Baseline + sensitivity': baseline + gains}

# C=1 and the saved folds define the primary analysis; no model selection occurs here.
C = 1.0
probabilities = pd.DataFrame(index=examples.index)
for name, columns in feature_sets.items():
    probabilities[name] = np.nan
    for fold in sorted(examples.fold.unique()):
        train = examples.fold.ne(fold)
        test = examples.fold.eq(fold)
        if not columns:
            probabilities.loc[test, name] = y[train].mean()
            continue
        predictor = make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler(), LogisticRegression(C=C, tol=1e-8, max_iter=2000))
        predictor.fit(examples.loc[train, columns], y[train])
        probabilities.loc[test, name] = predictor.predict_proba(examples.loc[test, columns])[:, 1]
        assert predictor[-1].n_iter_.max() < 2000, 'Logistic regression did not converge.'
assert np.isfinite(probabilities).all().all()
# Saved predictions define the original held-out comparison.
# Library versions and optimizer stopping criteria can shift refitted probabilities.
# New ablations use the same stricter tolerance throughout; report drift rather than hiding it.
refit_rows = []
for name, column in [('Baseline', 'p_baseline'), ('Baseline + sensitivity', 'p_augmented')]:
    refit_rows.append(dict(model=name, max_probability_difference=float(np.max(np.abs(probabilities[name]-examples[column])))))
pd.DataFrame(refit_rows).to_csv(TABLES / 'refit_diagnostics.csv', index=False)
np.testing.assert_allclose(scores(y, examples.p_baseline), [0.24806686516974524, 0.46738314483977406, 0.8398848614970111], atol=1e-12)
np.testing.assert_allclose(scores(y, examples.p_augmented), [0.24793803310506812, 0.4679892136902504, 0.8402005977940556], atol=1e-12)
pd.concat([examples[['puzzle_id', 'k', 'fold', 'solved_next5']], probabilities], axis=1).to_csv(TABLES / 'ablation_predictions.csv', index=False)

# Project choice: 2,000 paired cluster draws, with seed fixed for reproducibility.
# shortcut: models stay fitted; these intervals do not include training-set refitting uncertainty.
# Use a refitted cluster bootstrap if an unconditional training-procedure claim is needed.
n_bootstrap = 2000
bootstrap_seed = 20261128
multiplicities, codes = puzzle_draws(examples.puzzle_id, n_bootstrap, bootstrap_seed)
model_names = list(feature_sets)
point = np.array([scores(y, probabilities[name]) for name in model_names])
boot = np.empty((n_bootstrap, len(model_names), 3))
original_draws = np.empty((n_bootstrap, 3))
original_delta = (scores(y, examples.p_augmented)-scores(y, examples.p_baseline)) * [-1, 1, 1]
for b, counts in enumerate(multiplicities):
    weights = counts[codes]
    assert np.unique(y[weights > 0]).size == 2, 'Bootstrap sample lacks a class.'
    original_draws[b] = (scores(y, examples.p_augmented, weights)-scores(y, examples.p_baseline, weights)) * [-1, 1, 1]
    for m, name in enumerate(model_names):
        boot[b, m] = scores(y, probabilities[name], weights)
low, high = np.quantile(boot, [0.025, 0.975], axis=0)
rows = []
for m, name in enumerate(model_names):
    for j, metric in enumerate(METRICS):
        rows.append(dict(model=name, metric=metric, estimate=point[m, j], lower=low[m, j], upper=high[m, j]))
intervals = pd.DataFrame(rows)
intervals.to_csv(TABLES / 'ablation_intervals.csv', index=False)

# Positive differences mean improvement in every metric; pairing cancels shared sampling variation.
pairs = [('Baseline', 'Baseline + sensitivity'), ('Trajectory', 'Trajectory + sensitivity')]
difference_rows = []
for base, augmented in pairs:
    i, j = model_names.index(base), model_names.index(augmented)
    delta = (point[j] - point[i]) * [-1, 1, 1]
    draws = (boot[:, j] - boot[:, i]) * [-1, 1, 1]
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
    for k, metric in enumerate(METRICS):
        difference_rows.append(dict(comparison=augmented + ' minus ' + base, metric=metric, estimate=delta[k], lower=lo[k], upper=hi[k]))
    pd.DataFrame(draws, columns=METRICS).to_csv(TABLES / ('bootstrap_full.csv' if base == 'Baseline' else 'bootstrap_trajectory.csv'), index=False)
original_low, original_high = np.quantile(original_draws, [0.025, 0.975], axis=0)
for j, metric in enumerate(METRICS):
    difference_rows.append(dict(comparison='Original saved baseline + sensitivity minus baseline', metric=metric, estimate=original_delta[j], lower=original_low[j], upper=original_high[j]))
pd.DataFrame(original_draws, columns=METRICS).to_csv(TABLES / 'bootstrap_original.csv', index=False)
differences = pd.DataFrame(difference_rows)
differences.to_csv(TABLES / 'paired_differences.csv', index=False)

# Numerical stability of percentile endpoints, not additional independent evidence.
convergence = []
for n in [1000, 2000]:
    draws = original_draws[:n]
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
    for j, metric in enumerate(METRICS):
        convergence.append(dict(draws=n, metric=metric, lower=lo[j], upper=hi[j]))
pd.DataFrame(convergence).to_csv(TABLES / 'bootstrap_stability.csv', index=False)

# Secondary checks are all reported, never searched for a preferred conclusion.
# Split seeds test partition dependence; C tests penalty strength; k>5 removes initialization.
checks = []
settings = [(seed, 1.0, False) for seed in [123, 124, 125, 126, 127]] + [(123, c, False) for c in [0.1, 10.0]] + [(123, 1.0, True)]
for seed, penalty_C, exclude_initial in settings:
    data = examples.loc[examples.k.gt(5) if exclude_initial else np.ones(len(examples), dtype=bool)].reset_index(drop=True)
    target = data.solved_next5.to_numpy()
    if seed == 123:
        splits = [(np.flatnonzero(data.fold.ne(f)), np.flatnonzero(data.fold.eq(f))) for f in sorted(data.fold.unique())]
    else:
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        splits = list(cv.split(data[baseline], target, data.puzzle_id))
    estimates = []
    fitted_probabilities = []
    for columns in [baseline, baseline + gains]:
        p = np.full(len(data), np.nan)
        for train, test in splits:
            assert set(data.puzzle_id.iloc[train]).isdisjoint(data.puzzle_id.iloc[test])
            predictor = make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler(), LogisticRegression(C=penalty_C, tol=1e-8, max_iter=2000))
            predictor.fit(data.iloc[train][columns], target[train])
            p[test] = predictor.predict_proba(data.iloc[test][columns])[:, 1]
            assert predictor[-1].n_iter_.max() < 2000
        estimates.append(scores(target, p))
        fitted_probabilities.append(p)
    delta = (estimates[1] - estimates[0]) * [-1, 1, 1]
    if exclude_initial:
        # This changes the endpoint population; give its own paired uncertainty, not a significance claim.
        later_counts, later_codes = puzzle_draws(data.puzzle_id, n_bootstrap, bootstrap_seed)
        later_draws = []
        for count in later_counts:
            weights = count[later_codes]
            later_draws.append((scores(target, fitted_probabilities[1], weights)-scores(target, fitted_probabilities[0], weights)) * [-1, 1, 1])
        lo, hi = np.quantile(later_draws, [0.025, 0.975], axis=0)
        pd.DataFrame(dict(metric=METRICS, estimate=delta, lower=lo, upper=hi)).to_csv(TABLES / 'excluding_initial_intervals.csv', index=False)
    for j, metric in enumerate(METRICS):
        checks.append(dict(split_seed=seed, C=penalty_C, exclude_k5=exclude_initial, endpoints=len(data), metric=metric, baseline=estimates[0][j], augmented=estimates[1][j], improvement=delta[j]))
pd.DataFrame(checks).to_csv(TABLES / 'prediction_robustness.csv', index=False)

# Eight puzzles with early and late eligible endpoints; selection uses timing, not measured gains.
# This purposeful subset checks measurement stability, not population representativeness.
candidates = examples.groupby('puzzle_id').k.agg(['min', 'max'])
candidates = candidates.index[(candidates['min'] == 5) & (candidates['max'] >= 75)].to_numpy()
rng = np.random.default_rng(20261128)
selected = sorted(rng.choice(candidates, size=8, replace=False))
subset_rows = []
for puzzle in selected:
    available = examples.loc[examples.puzzle_id.eq(puzzle)].sort_values('k')
    for k in [5, 25, 75]:
        row = available.iloc[(available.k - k).abs().argmin()]
        subset_rows.append(dict(puzzle_id=puzzle, folder_name=row.folder.split('/')[-1], k=int(row.k)))
subset = pd.DataFrame(subset_rows).drop_duplicates(['puzzle_id', 'k'])
subset.to_csv(TABLES / 'direction_subset.csv', index=False)

# A cheap check of direction-count dependence uses existing vectors; it is not a new-seed test.
measured = subset.merge(sensitivity, on=['puzzle_id', 'k'], validate='one_to_one')
direction_gains = measured[[f'G_fwd_{i}' for i in range(5)]].to_numpy()
assert np.isfinite(direction_gains).all() and (direction_gains > 0).all()
count_rows = []
for n in [1, 3, 5]:
    for i, row in measured.iterrows():
        count_rows.append(dict(puzzle_id=row.puzzle_id, k=row.k, directions=n, median=np.median(direction_gains[i, :n]), sampled_max=direction_gains[i, :n].max()))
pd.DataFrame(count_rows).to_csv(TABLES / 'existing_direction_counts.csv', index=False)

metadata = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__, bootstrap_draws=n_bootstrap, bootstrap_seed=bootstrap_seed, interval='paired whole-puzzle percentile, 95%, fixed fitted predictions', endpoints=len(examples), puzzles=examples.puzzle_id.nunique(), positives=int(y.sum()), zero_gradients=int(examples.zero_gradient.sum()), primary_C=C, refit_tolerance=1e-8, primary_folds='original saved fold assignments', direction_subset_puzzles=8)
(TABLES / 'analysis_settings.json').write_text(json.dumps(metadata, indent=2) + '\n')
print(differences.to_string(index=False))
print('Saved six-model ablations, bootstrap intervals, and bounded-check subset.')

# Summarize the feature comparisons; intervals condition on the fitted predictions.
lines = ['| Predictor | Log loss (95% CI) | Average precision (95% CI) | ROC AUC (95% CI) |', '|---|---|---|---|']
for name in model_names:
    entries = []
    for metric in METRICS:
        row = intervals.loc[intervals.model.eq(name) & intervals.metric.eq(metric)].iloc[0]
        entries.append(f'{row.estimate:.4f} [{row.lower:.4f}, {row.upper:.4f}]')
    lines.append('| ' + name + ' | ' + ' | '.join(entries) + ' |')
(TABLES / 'ablation_table.md').write_text('\n'.join(lines) + '\n')
