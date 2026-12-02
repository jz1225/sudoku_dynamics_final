# Rebuild figures from committed trajectories, notebook outputs, and analysis tables.
# CPU: python final_report/plot_figures.py. Run analyze.py only to recompute tables.
# Outputs: PDF/PNG figures plus the historical pilot table used for Figure 3.
import json
from html.parser import HTMLParser
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
from common import ROOT, DATA, TABLES, FIGURES, COLORS, METRICS, plot_style, save_figure

plot_style()
blue, orange, green, gray = COLORS['baseline'], COLORS['augmented'], COLORS['valid'], COLORS['reference']

# Figure 1: show task completion, residual movement, and applied damping side by side.
trajectory = pd.read_csv(ROOT / 'sudoku_pilot/metrics.csv')
summary = json.loads((ROOT / 'sudoku_pilot/summary.json').read_text())
fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.1), layout='constrained')
axes[0].plot(trajectory.iteration, trajectory.blank_accuracy, color=blue, label='Blank-cell accuracy')
axes[0].step(trajectory.iteration, trajectory.valid.astype(int), where='post', color=green, ls='--', label='Exact validity')
axes[0].set(title='(a) Decoded output', ylabel='Accuracy / validity', ylim=(-0.03, 1.05))
axes[1].semilogy(trajectory.iteration, trajectory.r_map, color=blue, label='Map residual')
axes[1].semilogy(trajectory.iteration, trajectory.r_step, color=orange, ls='--', label='Step residual')
axes[1].axhline(summary['fp_thresh'], color=gray, ls=':', lw=1)
axes[1].set(title='(b) Relative residuals', ylabel='Relative residual')
axes[2].plot(trajectory.iteration, trajectory.eta_applied, color=blue, label=r'Applied $\eta_{k-1}$')
axes[2].set(title='(c) Adaptive damping', ylabel=r'$\eta_{k-1}$')
for ax in axes:
    ax.set_xlabel('Iteration $k$')
    ax.axvline(summary['first_valid_iteration'], color=green, ls=':', lw=1)
    ax.axvline(summary['first_residual_crossing'], color=gray, ls=':', lw=1)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.24))
save_figure(fig, '01_trajectory')
plt.close(fig)

# Figure 2: each pointwise interval uses 200 independent puzzle indicators.
# Wilson intervals show binomial uncertainty; they are not simultaneous curve bands.
curves = pd.read_csv(DATA / 'main/population_curves.csv')
population = pd.read_csv(DATA / 'main/results.csv')
n = len(population)
z = 1.959963984540054
fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.3), layout='constrained')
for column, label, color, style in [('valid', 'Currently valid', green, '-'), ('ever_valid', 'Valid at least once', blue, '--'), ('ever_crossed', 'Residual threshold crossed', orange, '-')]:
    p = curves[column].to_numpy()
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    radius = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    axes[0].plot(curves.iteration, p, color=color, ls=style, label=label)
    axes[0].fill_between(curves.iteration, center-radius, center+radius, color=color, alpha=0.10, linewidth=0)
axes[0].set(title='(a) Population event fractions', xlabel='Iteration $k$', ylabel='Fraction of 200 puzzles', ylim=(0, 1))
both = population.dropna(subset=['k_solve', 'k_res'])
axes[1].scatter(both.k_solve, both.k_res, s=20, color=blue, alpha=0.55, linewidths=0)
axes[1].plot([0, 100], [0, 100], color=gray, ls=':', lw=1)
axes[1].set(title='(b) First event times', xlabel='First valid iteration', ylabel='First residual-crossing iteration', xlim=(0, 100), ylim=(0, 100))
fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncol=3)
save_figure(fig, '02_population')
plt.close(fig)

# Historical pilot values are available as a fully printed HTML table in the notebook.
# Preserve its displayed precision and provenance; do not present this extraction as a new GPU run.
class PrintedTable(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows, self.row, self.value, self.in_cell = [], [], '', False
    def handle_starttag(self, tag, attrs):
        if tag == 'tr':
            self.row = []
        if tag in ('td', 'th'):
            self.in_cell, self.value = True, ''
    def handle_data(self, data):
        if self.in_cell:
            self.value += data
    def handle_endtag(self, tag):
        if tag in ('td', 'th'):
            self.row.append(self.value.strip())
            self.in_cell = False
        if tag == 'tr':
            self.rows.append(self.row)

notebook = json.loads((ROOT / 'sudoku_pilot/Sensitivity_pilot.ipynb').read_text())
html_tables = [''.join(o.get('data', {}).get('text/html', [])) for cell in notebook['cells'] for o in cell.get('outputs', [])]
pilot_html = next(h for h in html_tables if 'G_fwd_median' in h and 'PTg_norm' in h)
parser = PrintedTable()
parser.feed(pilot_html)
pilot = pd.DataFrame([r[1:] for r in parser.rows[1:]], columns=parser.rows[0][1:]).apply(pd.to_numeric)
assert len(pilot) == 19 and pilot.k.tolist() == list(range(5, 96, 5))
pilot.to_csv(TABLES / 'pilot_gains_from_notebook.csv', index=False)
fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.1), layout='constrained')
for ax, data in [(axes[0], pilot), (axes[1], pilot.loc[pilot.k >= 10])]:
    for column, label, color, marker, style in [('G_fwd_median', 'Forward median', blue, 'o', '-'), ('G_fwd_max_sampled', 'Forward sampled max.', blue, 's', '--'), ('G_bwd', 'Backward', orange, '^', '-')]:
        ax.semilogy(data.k, data[column], color=color, marker=marker, ls=style, label=label)
    ax.axhline(1, color=gray, ls=':', lw=1)
    ax.set_ylabel('Five-update gain')
axes[0].set_title('(a) All windows')
axes[1].set_title(r'(b) Detail: $k\geq10$')
late = pilot.loc[pilot.k >= 10]
axes[2].semilogy(late.k, late.g_norm, color=blue, marker='o', label=r'$\|g_k\|_2$')
axes[2].semilogy(late.k, late.PTg_norm, color=orange, marker='s', ls='--', label=r'$\|P^\top g_k\|_2$')
axes[2].set(title=r'(c) Gradient norms: $k\geq10$', ylabel='Euclidean norm')
for ax in axes:
    ax.set_xlabel('Window endpoint $k$')
    ax.axvline(53, color=green, ls=':', lw=1)
    ax.axvline(63, color=gray, ls=':', lw=1)
handles, labels = axes[0].get_legend_handles_labels()
h2, l2 = axes[2].get_legend_handles_labels()
fig.legend(handles+h2, labels+l2, loc='outside lower center', ncol=5)
save_figure(fig, '03_pilot_sensitivity')
plt.close(fig)

# Figure 4: each metric gets its own axis; unlike point-only comparisons, intervals show precision.
predictions = pd.read_csv(DATA / 'sensitivity/heldout_predictions.csv')
predictions = predictions.rename(columns={'p_baseline': 'Baseline', 'p_augmented': 'Baseline + sensitivity'})
differences = pd.read_csv(TABLES / 'paired_differences.csv')
primary = differences.loc[differences.comparison.eq('Original saved baseline + sensitivity minus baseline')].set_index('metric')
fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.0), layout='constrained')
for name, color, style in [('Baseline', blue, '-'), ('Baseline + sensitivity', orange, '--')]:
    precision, recall, _ = precision_recall_curve(predictions.solved_next5, predictions[name])
    axes[0].step(recall, precision, where='post', color=color, ls=style, label=name)
axes[0].axhline(predictions.solved_next5.mean(), color=gray, ls=':', lw=1)
axes[0].set(title='(a) Held-out predictions', xlabel='Recall', ylabel='Precision', xlim=(0, 1), ylim=(0, 1.03))
for ax, metric, letter in zip(axes[1:], METRICS, 'bcd'):
    row = primary.loc[metric]
    ax.errorbar(row.estimate, 0, xerr=[[row.estimate-row.lower], [row.upper-row.estimate]], fmt='o', color=orange, capsize=4)
    ax.axvline(0, color=gray, ls=':', lw=1)
    ax.set(title=f'({letter}) {metric}', xlabel='Improvement', yticks=[], ylim=(-1, 1))
    ax.ticklabel_format(axis='x', style='sci', scilimits=(-2, 2), useMathText=True)
fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncol=2)
save_figure(fig, '04_predictive_value')
plt.close(fig)

# Figure 5: compare feature sets with paired-draw marginal intervals, not coefficient magnitudes.
intervals = pd.read_csv(TABLES / 'ablation_intervals.csv')
models = intervals.model.drop_duplicates().tolist()
fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.4), sharey=True, layout='constrained')
for ax, metric, letter in zip(axes, METRICS, 'abc'):
    data = intervals.loc[intervals.metric.eq(metric)].set_index('model').loc[models]
    for i, (name, row) in enumerate(data.iterrows()):
        color = orange if 'sensitivity' in name.lower() else blue
        if name == 'Constant':
            color = gray
        ax.errorbar(row.estimate, i, xerr=[[row.estimate-row.lower], [row.upper-row.estimate]], fmt='s' if 'sensitivity' in name.lower() else 'o', color=color, capsize=3)
    ax.set(title=f'({letter}) {metric}', xlabel=metric, yticks=range(len(models)))
axes[0].set_yticklabels(models)
axes[0].invert_yaxis()
save_figure(fig, '05_ablations')
plt.close(fig)

# Figure 6: a completed, limited diagnostic using existing directions only.
counts = pd.read_csv(TABLES / 'existing_direction_counts.csv', dtype={'puzzle_id': str})
reference = counts.loc[counts.directions.eq(5)].set_index(['puzzle_id', 'k'])
fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2), layout='constrained')
for ax, column, letter in zip(axes, ['median', 'sampled_max'], 'ab'):
    for n, color, marker, shift in [(1, blue, 'o', -0.06), (3, orange, 's', 0.06)]:
        selected = counts.loc[counts.directions.eq(n)].set_index(['puzzle_id', 'k'])
        ratio = np.log10(selected[column] / reference[column])
        for i, k in enumerate(sorted(selected.index.get_level_values('k').unique())):
            values = ratio.loc[ratio.index.get_level_values('k') == k]
            ax.scatter(np.full(len(values), i+shift), values, s=23, color=color, marker=marker, alpha=0.55, label=f'{n} direction(s)' if i == 0 else None)
    ax.axhline(0, color=gray, ls=':', lw=1)
    ax.set(title=f'({letter}) '+('Median gain' if column == 'median' else 'Sampled maximum'), xlabel='Window endpoint $k$', ylabel=r'$\log_{10}(G_n/G_5)$', xticks=range(3), xticklabels=[5, 25, 75])
fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncol=2)
save_figure(fig, '06_existing_direction_counts')
plt.close(fig)

# Figure 7 exists only after the new-seed GPU experiment has actually completed.
new_seed_file = TABLES / 'direction_seed_check.csv'
if new_seed_file.exists():
    measured = pd.read_csv(new_seed_file)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2), layout='constrained')
    for ax, column, letter in zip(axes, ['median', 'sampled_max'], 'ab'):
        x, yy = measured[f'{column}_123'], measured[f'{column}_456']
        points = ax.scatter(x, yy, c=measured.k, cmap='cividis', vmin=5, vmax=75, s=28)
        lo, hi = min(x.min(), yy.min()), max(x.max(), yy.max())
        ax.plot([lo, hi], [lo, hi], color=gray, ls=':', lw=1)
        ax.set(xscale='log', yscale='log', title=f'({letter}) '+column.replace('_', ' ').capitalize(), xlabel='Gain: seed 123', ylabel='Gain: seed 456')
    fig.colorbar(points, ax=axes, label='Window endpoint $k$', ticks=[5, 25, 75])
    save_figure(fig, '07_direction_seed_check')
    plt.close(fig)
print('Saved figures to', FIGURES)
