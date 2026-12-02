import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('LOOPSCAPE_CACHE_DIR', str(ROOT / 'checkpoints'))
os.environ['MPLBACKEND'] = 'Agg'
sys.path.insert(0, str(ROOT / 'sudoku_main_200'))
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from loopscape import get_solver
from sudoku_trajectory import record_trajectory

data = ROOT / 'sudoku_main_200/sudoku_200/results'
expected = json.loads((data / 'checkpoint_settings.json').read_text())
assert torch.cuda.is_available(), 'Trajectory generation requires a CUDA-capable GPU and CUDA-enabled PyTorch.'
solver = get_solver('fprm', task='sudoku', device='cuda')
digest = hashlib.sha256()
for name, value in solver.model.state_dict().items():
    digest.update(name.encode())
    digest.update(str((value.dtype, tuple(value.shape))).encode())
    digest.update(value.detach().cpu().contiguous().numpy().tobytes())
assert digest.hexdigest() == expected['weights_sha256'], 'Original checkpoint hash mismatch'
print('Checkpoint hash verified; GPU:', torch.cuda.get_device_name(), flush=True)
subset = pd.read_csv(ROOT / 'final_report/tables/direction_subset.csv', dtype={'puzzle_id': str})
manifest = pd.read_csv(data / 'manifest.csv', dtype={'question': str, 'answer': str})
output = ROOT / 'regenerated/main'
output.mkdir(parents=True, exist_ok=True)
for folder in subset.folder_name.unique():
    item = manifest.loc[manifest.puzzle_id.eq(int(folder.split('_')[1]))].iloc[0]
    target = output / folder
    if (target / 'verified.json').exists():
        continue
    seed = int(item.run_seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    start = time.perf_counter()
    run = record_trajectory(solver, item.question, steps=100, fp_thresh=0.02,
                            output_dir=target, verify_prefix=True, progress_every=25)
    for figure in run['figures']:
        plt.close(figure)
    metadata = json.loads((target / 'metadata.json').read_text())
    assert metadata['config'] == expected['config'], 'Original configuration mismatch'
    assert metadata['weights_sha256'] == expected['weights_sha256']
    assert run['summary']['baseline_prefix_check'].startswith('passed:')
    reference = json.loads((target / 'reference.json').read_text())['solution']
    assert ''.join(str(x) for x in np.asarray(reference).ravel()) == item.answer
    verification = dict(puzzle_id=int(item.puzzle_id), seed=seed, seconds=time.perf_counter()-start)
    (target / 'verified.json').write_text(json.dumps(verification, indent=2))
    print('VERIFIED', verification, flush=True)
    if '--first' in sys.argv:
        break
