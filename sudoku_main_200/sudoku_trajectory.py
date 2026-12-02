"""Record one continuous Loopscape FPRM Sudoku trajectory and plot it.
    from sudoku_trajectory import record_trajectory
    run = record_trajectory(solver, puzzle, steps=100, fp_thresh=0.02)
"""
from pathlib import Path
import csv
import hashlib
import inspect
import json
import platform
import time
import numpy as np

DEFAULT_PUZZLE = (
    '.....6.....7.3.4..5..8.....9.8.7.3...1.....9...'
    '498.7....2....4387....2......2....'
)


def parse_puzzle(puzzle):
    if not isinstance(puzzle, str) or len(puzzle) != 81:
        raise ValueError('Supply an 81-character puzzle string.')
    if any(c not in '.0123456789' for c in puzzle):
        raise ValueError('Only digits, dots, and zero blanks are allowed.')
    return np.array([0 if c in '.0' else int(c) for c in puzzle]).reshape(9, 9)


def units(grid):
    return list(grid) + list(grid.T) + [
        grid[r:r+3, c:c+3].ravel() for r in (0, 3, 6) for c in (0, 3, 6)]


def violations(grid, clues):
    grid = np.asarray(grid).reshape(9, 9)
    good = [np.array_equal(np.sort(u), np.arange(1, 10)) for u in units(grid)]
    result = dict(V_row=9-sum(good[:9]), V_col=9-sum(good[9:18]),
                  V_box=9-sum(good[18:]),
                  V_digit=int(((grid < 1) | (grid > 9)).sum()),
                  V_clue=int(((clues != 0) & (grid != clues)).sum()))
    result['valid'] = not any(result.values())
    return result


def unique_reference(clues):
    """Independent exact backtracking solver. Stops after two solutions.

    The reference is used ONLY for offline accuracy, never as model input.
    Rejects inconsistent, unsatisfiable, or non-unique puzzles.
    """
    grid = clues.copy()
    for u in units(grid):
        filled = u[u != 0]
        if len(set(filled)) != len(filled):
            raise ValueError('Input clues conflict.')
    solutions = []

    def visit():
        if len(solutions) >= 2:
            return
        best = None
        options = None
        for r, c in zip(*np.where(grid == 0)):
            used = set(grid[r]) | set(grid[:, c]) | set(
                grid[r//3*3:r//3*3+3, c//3*3:c//3*3+3].ravel())
            allowed = [d for d in range(1, 10) if d not in used]
            if not allowed:
                return
            if options is None or len(allowed) < len(options):
                best, options = (r, c), allowed
                if len(options) == 1:
                    break
        if best is None:
            solutions.append(grid.copy())
            return
        for d in options:
            grid[best] = d
            visit()
            if len(solutions) >= 2:
                break
        grid[best] = 0

    visit()
    if len(solutions) != 1:
        raise ValueError(f'Expected unique solution; found {len(solutions)}'
                         ' (search stops at two).')
    return solutions[0]


def output_metrics(logits, clues, reference, previous=None):
    """All-token argmax preserves padding/blank outputs; margins use digits only."""
    z = np.asarray(logits).reshape(81, 11)
    if not np.isfinite(z).all():
        raise FloatingPointError('Non-finite output logits.')
    grid = (z.argmax(axis=-1)-1).reshape(9, 9)
    blank = clues.ravel() == 0
    # Token IDs 2..10 correspond to digits 1..9.
    digit_scores = z[:, 2:11]
    ranked = np.sort(digit_scores, axis=-1)
    margins = ranked[:, -1]-ranked[:, -2]
    m = violations(grid, clues)
    m.update(blank_accuracy=float((grid.ravel()[blank] == reference.ravel()[blank]).mean()),
             margin_mean=float(margins[blank].mean()),
             margin_min=float(margins[blank].min()),
             changed_fraction_all=None if previous is None else float((grid != previous).mean()),
             changed_fraction_blank=None if previous is None else float(
                 (grid.ravel()[blank] != previous.ravel()[blank]).mean()))
    return grid, margins, m


def plot_trajectory(csv_path, summary_path, output_dir=None):
    """Regenerate both figures from saved metrics, without rerunning the model."""
    import matplotlib.pyplot as plt
    csv_path, summary_path = Path(csv_path), Path(summary_path)
    out = Path(output_dir) if output_dir else csv_path.parent
    summary = json.loads(summary_path.read_text())
    with csv_path.open() as f:
        records = list(csv.DictReader(f))
    def col(name):
        return np.array([float(r[name]) if r[name] else np.nan for r in records])
    k = col('iteration')
    valid = np.array([r['valid'] == 'True' for r in records])
    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(9, 8), constrained_layout=True)
    ax[0].plot(k, col('blank_accuracy'), label='Blank-cell accuracy', color='#305D88')
    ax[0].step(k, valid.astype(float), where='mid', label='Exact validity',
               color='#147E86', alpha=.8)
    ax[0].set(ylabel='Accuracy / validity', ylim=(-.04, 1.04))
    for name, label in [('r_map', 'Map residual'), ('r_step', 'Step residual')]:
        # Zero values are clipped for display ONLY; raw saved data are unchanged.
        ax[1].semilogy(k, np.maximum(col(name), 1e-12), label=label)
    ax[1].axhline(summary['fp_thresh'], color='black', ls=':', label='Map stopping threshold')
    ax[1].set_ylabel('Relative residual')
    ax[2].step(k, col('eta_applied'), where='mid', color='#79509A', label='Applied damping')
    ax[2].set(xlabel='Iteration (prediction from H_k)', ylabel=r'$\eta_{k-1}$')
    for a in ax:
        for key, label, color in [('first_valid_iteration', 'First valid', '#147E86'),
                                   ('first_residual_crossing', 'First map crossing', '#A65705')]:
            if summary[key] is not None:
                a.axvline(summary[key], color=color, ls='--', alpha=.7,
                          label=f'{label}: {summary[key]}' if a is ax[0] else None)
        a.grid(alpha=.2)
        a.legend(fontsize=8, loc='best')
    fig.suptitle('One continuous Sudoku trajectory')
    fig.savefig(out/'trajectory.png', dpi=180)
    fig.savefig(out/'trajectory.pdf')
    fig2, bx = plt.subplots(2, 1, sharex=True, figsize=(9, 6), constrained_layout=True)
    bx[0].plot(k, col('margin_mean'), label='Mean digit margin')
    bx[0].plot(k, col('margin_min'), label='Minimum digit margin')
    bx[0].set_ylabel('Logit margin (blank cells)')
    for name in ['V_row', 'V_col', 'V_box', 'V_digit', 'V_clue']:
        bx[1].step(k, col(name), where='mid', label=name)
    bx[1].set(xlabel='Iteration', ylabel='Violation count')
    for a in bx:
        a.grid(alpha=.2)
        a.legend(fontsize=8)
    fig2.suptitle('Prediction confidence and Sudoku constraints')
    fig2.savefig(out/'output_diagnostics.png', dpi=180)
    fig2.savefig(out/'output_diagnostics.pdf')
    return fig, fig2


def record_trajectory(solver, puzzle=DEFAULT_PUZZLE, *, steps=100, fp_thresh=0.02,
                      output_dir='sudoku_run', checkpoint_id=None,
                      verify_prefix=True, progress_every=10):
    """Record all diagnostics, states and logits; create plots automatically.

    Uses the supplied model's current damping/precision settings, initialized
    once in the usual way. Explicitly sets the run cap and threshold temporarily.
    Restores config, training flags and optimizer method even if a run fails.
    Output directory must not exist, preventing accidental result replacement.
    verify_prefix=True performs an additional ordinary solve and compares EVERY
    grid and map residual through its first stop. This costs extra inference.
    checkpoint_id is a user-supplied provenance label; actual weights are hashed.
    Initializes the hidden state once, records all 100 loops while bypassing early stopping, saves states, logits, grids, residuals, and other diagnostics.
    """
    import torch
    import importlib.metadata as im
    if not isinstance(steps, int) or steps < 1 or fp_thresh <= 0:
        raise ValueError('steps must be a positive integer and fp_thresh positive.')
    clues = parse_puzzle(puzzle)
    if not (clues == 0).any():
        raise ValueError('This experiment requires originally blank cells.')
    reference = unique_reference(clues)
    model = solver.model
    if getattr(solver, 'name', None) != 'fprm':
        raise TypeError('This recorder supports Loopscape FPRM only.')
    if getattr(getattr(solver, 'task', None), 'name', 'sudoku') != 'sudoku':
        raise ValueError('Use the Sudoku checkpoint, not a Maze checkpoint.')
    optimizer = model.inner.L_optimizer
    config = model.config
    for name in ['max_iter_eval', 'fp_thresh', 'eps']:
        if not hasattr(config, name):
            raise RuntimeError(f'Unsupported Loopscape config: missing {name}')
    param = next(model.parameters())
    if param.dtype != torch.float32:
        raise ValueError('Use a float32-loaded solver for this baseline experiment.')
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/'reference.json').write_text(json.dumps(dict(
        puzzle=puzzle, solution=reference.tolist(), unique=True,
        source='Independent exact backtracking enumeration, stopping at two solutions'), indent=2))
    previous_config = dict(max_iter_eval=config.max_iter_eval, fp_thresh=config.fp_thresh)
    training_flags = [(module, module.training) for module in model.modules()]
    original_step = optimizer.step
    had_instance_step = 'step' in vars(optimizer)
    old_instance_step = vars(optimizer).get('step')
    def cpu(v):
        if torch.is_tensor(v):
            return v.detach().cpu().clone()
        if isinstance(v, dict):
            return {k: cpu(x) for k, x in v.items()}
        return v
    source_hashes = {}
    for obj in [type(model), type(optimizer), type(solver)]:
        path = inspect.getsourcefile(obj)
        if path and Path(path).exists():
            source_hashes[str(path)] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    weight_hash = hashlib.sha256()
    for name, value in model.state_dict().items():
        weight_hash.update(name.encode())
        weight_hash.update(str((value.dtype, tuple(value.shape))).encode())
        weight_hash.update(value.detach().cpu().contiguous().numpy().tobytes())
    try:
        version = im.version('loopscape')
    except im.PackageNotFoundError:
        version = 'not registered'
    metadata = dict(puzzle=puzzle, checkpoint_id=checkpoint_id,
        weights_sha256=weight_hash.hexdigest(), source_sha256=source_hashes,
        config=dict(config.model_dump() if hasattr(config, 'model_dump') else vars(config)),
        torch_version=torch.__version__, loopscape_version=version,
        numpy_version=np.__version__, python=platform.python_version(),
        device=str(param.device), dtype=str(param.dtype),
        cuda_version=torch.version.cuda, deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        initialization='Standard model.initial_carry/reset_carry; no injected latent',
        indexing='Row iteration k stores prediction at H_k and residual/update H_(k-1) -> H_k.',
        confidence='Top-two margin over digit tokens 2..10; grid argmax over all 11 tokens.',
        source_checked='Public Loopscape model.py and fixed_point.py; runtime guards verify semantics')
    metadata['config'].update(max_iter_eval=steps, fp_thresh=fp_thresh)
    (out/'metadata.json').write_text(json.dumps(metadata, indent=2, default=str))
    capture = []
    snapshots, all_logits, all_grids, all_margins, records = [], [], [], [], []
    initial_state = None
    def instrumented_step(state, proposal):
        # Capture the actual map proposal, not a second, possibly different forward.
        before = state['y'].detach().clone()
        eta = float(state['stepsize'].item())
        initial = cpu(state) if not snapshots else None
        updated = original_step(state, proposal)
        after = updated['y']
        r_map = float(((proposal-before).abs().max() / (proposal.abs().max()+config.eps)).item())
        r_step = float(((after-before).abs().max() / (after.abs().max()+config.eps)).item())
        expected = eta*proposal + (1-eta)*before
        torch.testing.assert_close(after, expected)
        if not np.isclose(r_map, float(updated['residues'].item()), rtol=2e-5, atol=1e-7):
            raise RuntimeError('Installed solver residual differs from the expected map residual.')
        capture.append((r_map, r_step, eta, initial, float(before.norm().item()),
                        float(after.norm().item()), float((after-before).norm().item())))
        return updated
    started = time.perf_counter()
    try:
        model.eval()
        config.max_iter_eval, config.fp_thresh = steps, fp_thresh
        optimizer.step = instrumented_step
        inputs = solver.task.encode(puzzle).to(param.device)
        if tuple(inputs.shape) != (1, 81):
            raise RuntimeError('Expected one encoded 81-cell puzzle.')
        expected_tokens = torch.tensor(clues.ravel()+1, device=param.device)
        if not torch.equal(inputs[0].long(), expected_tokens.long()):
            raise RuntimeError('Token encoding differs from digit+1 convention.')
        batch = dict(inputs=inputs, labels=torch.full_like(inputs, -100),
                     puzzle_identifiers=torch.zeros(1, dtype=torch.int32, device=param.device))
        carry = model.initial_carry(batch)
        previous_grid = None
        with torch.no_grad():
            for k in range(1, steps+1):
                capture.clear()
                carry, outputs = model(carry, batch)
                if len(capture) != 1:
                    raise RuntimeError('Expected exactly one fixed-point optimizer step per loop.')
                if int(carry.steps.item()) != k:
                    raise RuntimeError('Iteration counter reset unexpectedly.')
                rm, rs, eta, initial, norm_before, norm_after, change_l2 = capture[0]
                if k == 1:
                    initial_state = initial
                state = carry.inner_carry.z_L_state
                z = outputs['logits'].detach().float().cpu().numpy()
                if z.shape != (1, 81, 11):
                    raise RuntimeError(f'Expected logits (1,81,11), found {z.shape}')
                grid, margins, metrics = output_metrics(z, clues, reference, previous_grid)
                if not np.array_equal(grid, np.asarray(solver.task.decode(outputs['logits']))):
                    raise RuntimeError('Decoded grid differs from Loopscape task decoder.')
                eta_next = float(state['stepsize'].item())
                residual_stop, step_stop, cap_stop = rm < fp_thresh, eta_next < 1e-3, k >= steps
                halted = bool(carry.halted.item())
                if halted != (residual_stop or step_stop or cap_stop):
                    raise RuntimeError('Installed halting semantics differ; inspect this package revision.')
                record = dict(iteration=k, r_map=rm, r_step=rs, eta_applied=eta,
                    eta_next=eta_next, hidden_norm_before=norm_before, hidden_norm_after=norm_after,
                    actual_change_l2=change_l2, residual_below_threshold=residual_stop,
                    small_stepsize_stop=step_stop, cap_stop=cap_stop, wrapper_halted=halted,
                    elapsed_seconds=time.perf_counter()-started, **metrics)
                records.append(record)
                all_logits.append(z[0].copy()); all_grids.append(grid.copy()); all_margins.append(margins)
                snapshots.append(cpu(state))
                previous_grid = grid
                # Critical: halted=True would reset the state on the NEXT call.
                # Only suppress that reset. The optimizer history remains untouched.
                carry.halted = torch.zeros_like(carry.halted)
                if progress_every and (k % progress_every == 0 or k == steps):
                    print(f'{k:3d}/{steps}: valid={metrics["valid"]}, accuracy={metrics["blank_accuracy"]:.3f}, '
                          f'r_map={rm:.6g}, r_step={rs:.6g}, eta={eta:.4g}', flush=True)
        # Save results before optional extra verification, preserving expensive work.
        with (out/'metrics.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader(); writer.writerows(records)
        np.savez_compressed(out/'outputs.npz', logits=np.stack(all_logits),
            grids=np.stack(all_grids), digit_margins=np.stack(all_margins),
            clues=clues, blank_mask=(clues==0), reference=reference)
        torch.save(dict(initial_optimizer_state=initial_state, optimizer_states=snapshots,
                        batch=cpu(batch), metadata=metadata), out/'states.pt')
        first = lambda key: next((r['iteration'] for r in records if r[key]), None)
        valid = np.array([r['valid'] for r in records])
        sustained = np.logical_and.accumulate(valid[::-1])[::-1]
        summary = dict(iterations=steps, fp_thresh=fp_thresh,
            first_valid_iteration=first('valid'), first_residual_crossing=first('residual_below_threshold'),
            first_small_stepsize_stop=first('small_stepsize_stop'),
            first_wrapper_stop=first('wrapper_halted'),
            first_sustained_valid_through_budget=int(np.flatnonzero(sustained)[0]+1) if sustained.any() else None,
            validity_loss_iterations=(np.flatnonzero(valid[:-1] & ~valid[1:])+2).tolist(),
            final_valid=bool(valid[-1]), final_residual=records[-1]['r_map'],
            baseline_prefix_check='not requested',
            recorded_states='H_0 in initial_optimizer_state; H_1..H_N in optimizer_states',
            trajectory_elapsed_seconds=time.perf_counter()-started)
        stop = summary['first_wrapper_stop']
        summary['ordinary_stop_reasons'] = [key for key in ['residual_below_threshold','small_stepsize_stop','cap_stop']
                                            if records[stop-1][key]] if stop else []
        summary['valid_at_ordinary_stop'] = records[stop-1]['valid'] if stop else None
        (out/'summary.json').write_text(json.dumps(summary, indent=2))
        if had_instance_step:
            optimizer.step = old_instance_step
        else:
            del optimizer.step
        if verify_prefix:
            baseline = solver.solve(puzzle, max_iters=steps, fp_thresh=fp_thresh, return_intermediates=True)
            try:
                assert baseline.steps == stop, 'Stopping iteration differs.'
                np.testing.assert_array_equal(np.asarray(baseline.intermediates), np.stack(all_grids)[:stop])
                history = getattr(baseline, 'residuals', None)
                if history is None:
                    raise RuntimeError('Installed SolveResult lacks residuals history.')
                np.testing.assert_allclose(history, [r['r_map'] for r in records[:stop]], rtol=2e-5, atol=1e-7)
                assert bool(baseline.solved) == records[stop-1]['valid']
                summary['baseline_prefix_check'] = 'passed: all grids and map residuals through ordinary stop'
            except Exception as exc:
                summary['baseline_prefix_check'] = 'FAILED: '+str(exc)
                (out/'summary.json').write_text(json.dumps(summary, indent=2))
                raise RuntimeError('Prefix comparison failed; saved data require investigation.') from exc
        (out/'summary.json').write_text(json.dumps(summary, indent=2))
        figures = plot_trajectory(out/'metrics.csv', out/'summary.json')
        print(json.dumps(summary, indent=2))
        print('Saved to:', out)
        return dict(directory=out, summary=summary, records=records, figures=figures)
    finally:
        if had_instance_step:
            optimizer.step = old_instance_step
        elif 'step' in vars(optimizer):
            del optimizer.step
        for key, value in previous_config.items():
            setattr(config, key, value)
        for module, flag in training_flags:
            module.training = flag
