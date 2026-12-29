"""Temporal memory of unlike-neighbor fractions from one directed contact trajectory."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def products(x, lag):
    """Sum over columns and valid time origins. Zero padding prevents circular wrap."""
    nfft = 1 << (len(x) + lag - 1).bit_length()
    spectrum = np.fft.rfft(x, n=nfft, axis=0)
    return np.fft.irfft(np.sum(abs(spectrum)**2, axis=1), n=nfft)[:lag+1]


def curves(species, steps, edges, center, max_lag, dt_ps):
    """edges = rows (frame_index, center_index, neighbor_index), all zero based."""
    species, steps, edges = map(np.asarray, (species, steps, edges))
    if any(a.dtype.kind not in "iu" for a in (species, steps, edges)):
        raise ValueError("integer species, steps and edge indices required")
    if species.ndim != 1 or steps.ndim != 1 or edges.ndim != 2 or edges.shape[1] != 3:
        raise ValueError("expected species[N], steps[T] and edges[M,3]")
    n, length = len(species), len(steps)
    if not 0 <= max_lag < length or length < 2 or dt_ps <= 0 or not math.isfinite(dt_ps):
        raise ValueError("need two or more frames, 0 <= max_lag < T and positive timestep")
    stride = int(steps[1]) - int(steps[0])
    if stride <= 0 or any(int(s) != int(steps[0]) + k*stride for k, s in enumerate(steps)):
        raise ValueError("steps must be strictly increasing and equally spaced")
    chosen = species == center
    nc = int(chosen.sum())
    if nc < 2 or nc == n:
        raise ValueError("need at least two selected centers and a second species")
    t, i, j = edges.astype(np.int64, copy=False).T
    if (np.any(edges < 0) or np.any(edges[:, 0] >= length) or np.any(edges[:, 1:] >= n)
            or np.any(i == j)):
        raise ValueError("out-of-range index or self contact")
    keep = chosen[i]
    t, i, j = t[keep], i[keep], j[keep]
    i = np.cumsum(chosen)[i] - 1
    # Sort by directed contact, then frame. Each contact appears once per frame at most.
    pair = i*n + j
    order = np.lexsort((t, pair))
    pair, t, i, j = pair[order], t[order], i[order], j[order]
    if np.any((pair[1:] == pair[:-1]) & (t[1:] == t[:-1])):
        raise ValueError("duplicate directed contact")
    key = t*nc + i
    cn = np.bincount(key, minlength=length*nc)
    if not cn.all():
        raise ValueError("at least one selected center has no neighbors in a frame")
    inv = 1. / cn[key]
    unlike = (species[j] != center).astype(float)
    f = (np.bincount(key, weights=unlike) / cn).reshape(length, nc)
    mean = f.mean(axis=1)
    q = f - mean[:, None]
    norm = nc * (length - np.arange(max_lag+1))
    total = products(q, max_lag) / norm
    if total[0] <= 1e-28:
        raise ValueError("no resolved variance of the centered fraction")
    # For the passive-label control, subtract the group mean of each column of A_ij/CN_i.
    columns = np.bincount(t*n + j, weights=inv, minlength=length*n).reshape(length, n)
    mark = -products(columns, max_lag) / nc
    same = np.zeros(max_lag+1)
    starts = np.r_[0, np.flatnonzero(np.diff(pair)) + 1, len(pair)]
    batch = max(1, min(2048, 1_000_000 // length))
    for first in range(0, len(starts)-1, batch):
        last = min(first+batch, len(starts)-1)
        part = slice(starts[first], starts[last])
        cols = np.repeat(np.arange(last-first), np.diff(starts[first:last+1]))
        block = np.zeros((length, last-first))
        time = t[part]
        block[time, cols] = inv[part]
        mark += products(block, max_lag)
        block[time, cols] = inv[part] * (unlike[part] - mean[time])
        same += products(block, max_lag)
    same /= norm
    mark /= norm
    if mark[0] <= 0:
        raise ValueError("degenerate passive-label control")
    return dict(center=int(center), frames=length, centers=nc, mean_fraction=float(f.mean()),
                mean_CN=float(cn.mean()), time_ps=(np.arange(max_lag+1)*stride*dt_ps).tolist(),
                origins=(length-np.arange(max_lag+1)).tolist(),
                C=(total/total[0]).tolist(), C_mark=(mark/mark[0]).tolist(),
                total=total.tolist(), same=same.tolist(), distinct=(total-same).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contacts", type=Path, help="NPZ with species, steps, edges")
    parser.add_argument("--center", type=int, required=True)
    parser.add_argument("--max-lag", type=int, required=True, help="number of frame intervals")
    parser.add_argument("--dt-ps", type=float, required=True, help="time per simulation step in ps")
    args = parser.parse_args()
    try:
        with np.load(args.contacts, allow_pickle=False) as d:
            result = curves(d["species"], d["steps"], d["edges"], args.center, args.max_lag, args.dt_ps)
        print(json.dumps(result, allow_nan=False, indent=2))
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
