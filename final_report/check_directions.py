# Compare five random directions from two seeds on a fixed, bounded subset.
# Run after regenerate.py with --state-root regenerated/main.
# Inputs: states.pt, metrics.csv, and metadata.json; output: tables/direction_seed_check.csv.
import argparse
import hashlib
import json
import os
from pathlib import Path

# Share the checkpoint downloaded by regenerate.py on Linux and Windows.
os.environ.setdefault('LOOPSCAPE_CACHE_DIR', str(Path(__file__).resolve().parents[1] / 'checkpoints'))
import numpy as np
import pandas as pd
import torch
from torch.func import jvp
from torch.nn.attention import sdpa_kernel, SDPBackend
from loopscape import get_solver
from common import DATA, TABLES

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--state-root', type=Path, required=True, help='Directory containing puzzle_*/states.pt and metrics.csv')
args = parser.parse_args()
subset = pd.read_csv(TABLES / 'direction_subset.csv', dtype={'puzzle_id': str})
assert subset.puzzle_id.nunique() == 8 and len(subset) == 24
missing = [str(args.state_root / name / 'states.pt') for name in subset.folder_name.unique() if not (args.state_root / name / 'states.pt').exists()]
if missing:
    raise FileNotFoundError('Missing trajectory states. Run python regenerate.py, then use --state-root regenerated/main:\n' + '\n'.join(missing))
assert torch.cuda.is_available(), 'This experiment requires a CUDA-capable GPU and CUDA-enabled PyTorch.'
solver = get_solver('fprm', task='sudoku', device='cuda')
model = solver.model
model.eval()
model.requires_grad_(False)
inner = model.inner
device = next(model.parameters()).device
weight_hash = hashlib.sha256()
for name, value in model.state_dict().items():
    weight_hash.update(name.encode())
    weight_hash.update(str((value.dtype, tuple(value.shape))).encode())
    weight_hash.update(value.detach().cpu().contiguous().numpy().tobytes())

# Fixed before measurement: seed 123 repeats the original scheme; 456 is independent.
seeds = [123, 456]
n_directions = 5
rows = []

def update(H):
    # eta and puzzle embeddings are fixed at the current recorded update.
    return H + eta * (inner.L_level(H, input_embeddings, **seq_info) - H)

with sdpa_kernel(SDPBackend.MATH), torch.enable_grad():
    for puzzle, endpoints in subset.groupby('puzzle_id', sort=True):
        folder = args.state_root / endpoints.folder_name.iloc[0]
        # Load trusted recorder output only: these files contain Python metadata.
        saved = torch.load(folder / 'states.pt', map_location='cpu', weights_only=False)
        assert saved['metadata']['weights_sha256'] == weight_hash.hexdigest(), 'Checkpoint mismatch.'
        assert saved['metadata']['config'] == json.loads((folder / 'metadata.json').read_text())['config']
        states = [saved['initial_optimizer_state']['y']] + [s['y'] for s in saved['optimizer_states']]
        metrics = pd.read_csv(folder / 'metrics.csv').set_index('iteration')
        inputs = saved['batch']['inputs'].to(device)
        puzzle_ids = saved['batch']['puzzle_identifiers'].to(device)
        encoded = solver.task.encode(puzzle.replace('0', '.')).to(device)
        assert torch.equal(inputs, encoded), 'Puzzle identity mismatch.'
        with torch.no_grad():
            input_embeddings = inner._input_embeddings(inputs, puzzle_ids).detach()
            cos_sin = None
            if hasattr(inner, 'rotary_emb'):
                cos, sin = inner.rotary_emb()
                length = input_embeddings.shape[1]
                cos_sin = (cos[:length].detach(), sin[:length].detach())
        seq_info = {'cos_sin': cos_sin, 'puzzle_emb_len': inner.puzzle_emb_len}
        directions = {}
        for seed in seeds:
            generator = torch.Generator(device=device).manual_seed(seed)
            vectors = torch.randn((n_directions, *states[0].shape), device=device, dtype=states[0].dtype, generator=generator)
            vectors /= vectors.flatten(1).norm(dim=1).reshape(n_directions, 1, 1, 1)
            directions[seed] = vectors
        for k in endpoints.k:
            row = dict(puzzle_id=puzzle, k=int(k))
            window = [states[j].to(device) for j in range(k-5, k+1)]
            etas = metrics.loc[list(range(k-4, k+1)), 'eta_applied'].to_numpy()
            # Replay first to detect checkpoint, backend, or schedule incompatibility.
            with torch.no_grad():
                replay = window[0]
                for eta in etas:
                    replay = update(replay)
                replay_error = (replay-window[-1]).norm() / window[-1].norm().clamp_min(1e-12)
            row['replay_error'] = replay_error.item()
            assert row['replay_error'] < 1e-4, 'Replay mismatch; investigate before interpreting gains.'
            for seed in seeds:
                tangents = [u.clone() for u in directions[seed]]
                for j in range(5):
                    eta = float(etas[j])
                    for d in range(n_directions):
                        _, propagated = jvp(update, (window[j].detach(),), (tangents[d],))
                        tangents[d] = propagated.detach()
                gains = np.array([t.norm().item() for t in tangents])
                assert np.isfinite(gains).all() and (gains > 0).all()
                row[f'median_{seed}'] = np.median(gains)
                row[f'sampled_max_{seed}'] = gains.max()
                row.update({f'gain_{seed}_{d}': gain for d, gain in enumerate(gains)})
            rows.append(row)
        print(f'Completed {len(rows)}/{len(subset)} windows', flush=True)

result = pd.DataFrame(rows)
assert len(result) == len(subset)
original = pd.read_csv(DATA / 'sensitivity/sensitivity_features.csv', dtype={'puzzle_id': str})
result = result.merge(original[['puzzle_id', 'k', 'G_fwd_median', 'G_fwd_max_sampled']], on=['puzzle_id', 'k'], validate='one_to_one')
# Report old-versus-new seed-123 drift separately from the fresh paired-seed comparison.
result['log10_reproduction_median'] = np.log10(result.median_123 / result.G_fwd_median)
result['log10_reproduction_sampled_max'] = np.log10(result.sampled_max_123 / result.G_fwd_max_sampled)
for measure in ['median', 'sampled_max']:
    result[f'log10_ratio_{measure}'] = np.log10(result[f'{measure}_456'] / result[f'{measure}_123'])
result.to_csv(TABLES / 'direction_seed_check.csv', index=False)
(TABLES / 'direction_settings.json').write_text(json.dumps(dict(seeds=seeds, directions=n_directions, window=5, weights_sha256=weight_hash.hexdigest(), torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(device), interpretation='Local directional-summary stability only; not operator-norm convergence or population prediction robustness.'), indent=2) + '\n')
print(result[['k', 'log10_ratio_median', 'log10_ratio_sampled_max']].to_string(index=False))
