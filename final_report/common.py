# Shared paths, metric definitions, and plot style for the analysis scripts.
# Run scripts from any directory; inputs stay in the original result folders.
# Outputs: final_report/tables and final_report/figures.
from pathlib import Path
import numpy as np
from sklearn.metrics import log_loss, average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'final_report'
DATA = ROOT / 'sudoku_main_200/sudoku_200/results'
TABLES = REPORT / 'tables'
FIGURES = REPORT / 'figures'
TABLES.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)
METRICS = ['Log loss', 'Average precision', 'ROC AUC']
COLORS = {'baseline': '#0072B2', 'augmented': '#D55E00', 'forward': '#0072B2', 'backward': '#D55E00', 'valid': '#009E73', 'reference': '#777777'}


def scores(y, probability, weights=None):
    # Weights represent whole-puzzle multiplicities, not independent endpoint draws.
    return np.array([log_loss(y, probability, sample_weight=weights, labels=[0, 1]), average_precision_score(y, probability, sample_weight=weights), roc_auc_score(y, probability, sample_weight=weights)])


def puzzle_draws(groups, n_draws, seed):
    # Every endpoint from a sampled puzzle receives the same multiplicity.
    unique, codes = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    multiplicities = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=n_draws)
    return multiplicities, codes


def plot_style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'dejavuserif', 'font.size': 10, 'axes.titlesize': 10, 'axes.labelsize': 10, 'legend.fontsize': 9, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.7, 'axes.grid': True, 'grid.linewidth': 0.4, 'grid.alpha': 0.2, 'lines.linewidth': 1.8, 'lines.markersize': 4, 'legend.frameon': False, 'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white', 'pdf.fonttype': 42, 'ps.fonttype': 42})


def save_figure(fig, name):
    # Save a vector PDF and a PNG preview.
    fig.savefig(FIGURES / f'{name}.pdf', bbox_inches='tight')
    fig.savefig(FIGURES / f'{name}.png', dpi=180, bbox_inches='tight')
