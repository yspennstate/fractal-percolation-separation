"""Samples of planar fractal percolation and the clusters of removed squares.

Writes sample_n3.png, sample_n2.png, fillings.png, gaps.csv and gaps.pdf into the output directory.
Usage: python simulate.py OUTDIR
"""
import csv
import multiprocessing
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

SHADES = [(31, 78, 121), (217, 119, 6), (46, 125, 50), (142, 36, 90), (84, 110, 122), (178, 34, 34)]
OTHER = (176, 176, 176)
FRAME = (70, 70, 70)
# squares meeting only at a corner belong to one cluster of the limit set, almost surely
CORNERS = np.ones((3, 3), dtype=int)


def removed(N, p, n, rng):
    """Boolean array of side N**n: True where the level-n cell lies in a removed square."""
    mask = np.zeros((1, 1), dtype=bool)
    for k in range(1, n + 1):
        side = N ** k
        mask = np.repeat(np.repeat(mask, N, axis=0), N, axis=1)
        mask |= rng.random((side, side)) >= p
    return mask


def paint(mask, path, top=6, scale=1):
    lab, num = ndimage.label(mask, structure=CORNERS)
    area = np.bincount(lab.ravel())
    area[0] = 0
    order = np.argsort(area)[::-1][:top]
    colour = np.empty((num + 1, 3), dtype=np.uint8)
    colour[:] = OTHER
    colour[0] = (255, 255, 255)
    for i, c in enumerate(order):
        if c:
            colour[c] = SHADES[i % len(SHADES)]
    img = Image.fromarray(colour[lab])
    if scale > 1:
        img = img.resize((img.width * scale, img.height * scale), Image.NEAREST)
    img.save(path)


def fillings(N, p, n, rng, path):
    inner = removed(N, p, n, rng)
    s = inner.shape[0]
    pad = s // 4
    big = np.ones((s + 2 * pad, s + 2 * pad), dtype=bool)
    big[pad:pad + s, pad:pad + s] = inner
    lab, num = ndimage.label(big, structure=CORNERS)
    frame = lab[0, 0]
    img = np.full(big.shape + (3,), 255, dtype=np.uint8)
    boxes = ndimage.find_objects(lab)
    ids = [c for c in range(1, num + 1) if c != frame]
    ids.sort(key=lambda c: (lab[boxes[c - 1]] == c).sum(), reverse=True)
    # larger fillings first, so that a smaller cluster inside one of them keeps the outer shade
    taken = np.zeros(big.shape, dtype=bool)
    for i, c in enumerate(ids):
        box = boxes[c - 1]
        filled = ndimage.binary_fill_holes(lab[box] == c) & ~taken[box]
        img[box][filled] = SHADES[i] if i < len(SHADES) else OTHER
        taken[box] |= filled
    img[lab == frame] = FRAME
    Image.fromarray(img).resize((1000, 1000), Image.NEAREST).save(path)


def smallest_gap(mask):
    """Smallest sup-norm gap, in cells, between two clusters of sup-norm diameter at least 1/8.

    Returns None if there are fewer than two such clusters. A chessboard distance transform gives every cell its
    nearest large cluster; the shortest connection between two clusters passes through two neighbouring cells with
    different nearest clusters.
    """
    lab, num = ndimage.label(mask, structure=CORNERS)
    s = mask.shape[0]
    keep = np.zeros(num + 1, dtype=np.int32)
    for c, box in enumerate(ndimage.find_objects(lab), start=1):
        if 8 * max(box[0].stop - box[0].start, box[1].stop - box[1].start) >= s:
            keep[c] = c
    if np.count_nonzero(keep) < 2:
        return None
    big = keep[lab]
    dist, index = ndimage.distance_transform_cdt(big == 0, metric="chessboard", return_indices=True)
    near = big[index[0], index[1]]
    best = 4 * s
    for dx, dy in ((0, 1), (1, -1), (1, 0), (1, 1)):
        first = (slice(0, s - dx), slice(max(0, -dy), s - max(0, dy)))
        second = (slice(dx, s), slice(max(0, dy), s - max(0, -dy)))
        differ = near[first] != near[second]
        if differ.any():
            best = min(best, int((dist[first][differ] + dist[second][differ]).min()) + 1)
    # cells at grid distance d are closed squares with d - 1 cells between them
    return best - 1


def gaps_for(job):
    N, p, depth, samples = job
    rng = np.random.default_rng([N, int(round(100 * p)), depth])
    return [smallest_gap(removed(N, p, depth, rng)) for _ in range(samples)]


def plot(rows, path):
    """Two panels, one for each N, of the fraction of samples with a gap at most N**-n."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
    for ax, N in zip(axes, (3, 2)):
        probabilities = sorted({r[1] for r in rows if r[0] == N})
        for p, colour, marker in zip(probabilities, ("#1f4e79", "#d97706", "#2e7d32"), ("o", "s", "^")):
            sel = [r for r in rows if r[0] == N and r[1] == p and r[5] > 0]
            x = [r[3] for r in sel]
            y = np.array([r[5] / r[4] for r in sel])
            err = 2 * np.sqrt(y * (1 - y) / np.array([r[4] for r in sel]))
            ax.errorbar(x, y, yerr=err, color=colour, marker=marker, capsize=2, label="p = %.2f" % p)
        depth = next(r[2] for r in rows if r[0] == N)
        ax.set_title("N = %d, depth %d" % (N, depth))
        ax.set_xlabel("n")
        ax.set_yscale("log")
        ax.set_ylim(0.07, 1.25)
        ax.set_xticks(sorted({r[3] for r in rows if r[0] == N}))
        ax.legend(frameon=False, loc="lower left")
    axes[0].set_ylabel(r"fraction with a gap at most $N^{-n}$")
    fig.tight_layout()
    fig.savefig(path)


def main(out):
    os.makedirs(out, exist_ok=True)
    paint(removed(3, 0.86, 6, np.random.default_rng(20261225)), os.path.join(out, "sample_n3.png"))
    paint(removed(2, 0.92, 10, np.random.default_rng(20261226)), os.path.join(out, "sample_n2.png"))
    fillings(3, 0.86, 6, np.random.default_rng(20261227), os.path.join(out, "fillings.png"))
    # N: probabilities, depth of the construction, levels n for the thresholds N**-n, number of samples
    runs = {3: ([0.82, 0.86, 0.90], 7, range(1, 7), 1000), 2: ([0.86, 0.90, 0.94], 11, range(2, 10), 1000)}
    jobs = [(N, p, depth, samples) for N, (ps, depth, _, samples) in runs.items() for p in ps]
    with multiprocessing.Pool(len(jobs)) as pool:
        results = pool.map(gaps_for, jobs)
    rows = []
    for (N, p, depth, samples), gaps in zip(jobs, results):
        for n in runs[N][2]:
            hits = sum(g is not None and g <= N ** (depth - n) for g in gaps)
            rows.append((N, p, depth, n, samples, hits))
            print(N, p, depth, n, samples, hits, flush=True)
    with open(os.path.join(out, "gaps.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["N", "p", "depth", "n", "samples", "with_gap_at_most_N_to_minus_n"])
        w.writerows(rows)
    plot(rows, os.path.join(out, "gaps.pdf"))


if __name__ == "__main__":
    main(sys.argv[1])
