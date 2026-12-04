"""Block uncertainty for a matched portfolio of reservoir RMSE ratios."""

import numpy as np


def synchronized_rmse_ratios(candidates, references, truths, block, *, replicates=10_000, seed=1204):
    """Resample the same origin blocks at every site and retain all forecast leads."""
    candidate, reference, truth = (np.asarray(values, dtype=np.float64)
                                   for values in (candidates, references, truths))
    if candidate.shape != truth.shape or reference.shape != truth.shape or truth.ndim != 3:
        raise ValueError("Expected matching site-by-origin-by-lead arrays")
    sites, origins, leads = truth.shape
    if sites < 1 or leads != 72 or not 1 <= block <= origins or replicates < 1:
        raise ValueError("Invalid forecast dimensions or bootstrap settings")
    cells = []
    for predictions in (candidate, reference):
        errors = np.square(predictions - truth)
        cells.append(np.stack([errors[:, :, :h].mean(axis=2).T for h in (8, 72)], axis=2))
    # (origin, site, horizon, arm). One random start indexes every site.
    losses = np.stack(cells, axis=-1)
    if not np.isfinite(losses).all():
        raise ValueError("A forecast or target contains nonfinite values")
    extended = np.concatenate((losses, losses[:block]), axis=0)
    zero = np.zeros((1, *losses.shape[1:]))
    prefix = np.concatenate((zero, np.cumsum(extended, axis=0)))
    whole, remainder = divmod(origins, block)
    rng = np.random.default_rng(seed)
    draws = rng.integers(origins, size=(replicates, whole + bool(remainder)))
    complete = draws[:, :whole]
    totals = (prefix[complete + block] - prefix[complete]).sum(axis=1)
    if remainder:
        last = draws[:, -1]
        totals += prefix[last + remainder] - prefix[last]
    point, sampled = losses.mean(axis=0), totals / origins
    if np.any(point <= 0) or np.any(sampled <= 0):
        raise ValueError("A zero squared loss makes the log RMSE ratio undefined")
    # Each reservoir contributes equally despite the different measurement scales.
    by_site = np.sqrt(point[:, :, 0] / point[:, :, 1])
    point_ratio = np.exp(np.mean(np.log(by_site), axis=0))
    sampled_log_ratios = 0.5 * (np.log(sampled[..., 0]) - np.log(sampled[..., 1]))
    distribution = np.exp(sampled_log_ratios.mean(axis=1))
    return {
        str(h): {"geometric_rmse_ratio": float(point_ratio[i]),
                 "geometric_rmse_ratio_95pct_ci": np.quantile(distribution[:, i], [.025, .975]).tolist()}
        for i, h in enumerate((8, 72))
    }
