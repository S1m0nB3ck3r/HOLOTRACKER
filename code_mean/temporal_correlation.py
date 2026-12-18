# -*- coding: utf-8 -*-

"""
Filename: temporal_correlation.py

Description:
How long does the background of a hologram movie stay the same? Computation only, no interface
(the interface is mean_gui.py). Purpose: choose the length of a sliding mean.

The procedure, in four steps:
    1. mean hologram M of the whole movie (traitement_holo.calc_holo_moyen, the function used by
       Locate);
    2. each image divided by M: fluctuation  dI(t) = I(t) / M - 1. The fixed background pattern
       (dust, optics) disappears; what changes remains: drift, vibrations, bacteria, pixel noise;
    3. dI(t) compared with dI(t + tau) for lags tau from 1 image to the length of the movie;
    4. sliding means whose length is chosen from these measurements: sliding_background.py.

Two ways of comparing two images a = dI(t) and b = dI(t + tau), each with its spatial mean
subtracted, both averaged over `pairs` image pairs (t, t + tau) per lag:
    D(tau) = mean over the pixels of (a - b)^2  (mean squared difference). M is only a weight here:
             no bias from the global mean. D(1) ~ 2 x white-noise variance, then D rises with the
             drift, and levels off when the background is decorrelated. THIS IS THE CURVE TO READ:
             fit_D() derives the bounds of the sliding window from it.
    C(tau) = sum(a b) / sqrt(sum a^2 . sum b^2), correlation coefficient. Biased by the global mean:
             M contains the images themselves, so the dI are forced to zero mean over the movie, C
             turns negative at large lags, and its characteristic time depends on the length of the
             movie (on REEL/manip1: 5 images on 100-image segments, 25 images on 3000 images, whereas
             D is the same on both).
They are related: D = 2 sigma^2 (1 - C) for two images of equal variance sigma^2.
No spatial filtering: the measurement covers the whole spectrum of the images.

Lags: n_lags values in geometric progression from 1 to T - 1, rounded to integers, duplicates
removed (40 requested give 35 on 1000 images): dense at small lags, where the curves change
fast, sparse at large lags.

Cross-correlation peak of the RAW images I(t) and I(t + tau): its height stays close to 1 (the
fixed pattern dominates), but its POSITION gives the displacement of the fixed pattern between the
two images. A background vibrating as a whole shows up there. Plus the background trajectory:
displacement of each image relative to M along the movie.

Computation on the GPU (CuPy), image by image: nothing larger than one float image is allocated;
the movie stays in memory in its original type (uint8: 1 MB per image).

Script usage (no interface):
    python code_mean/temporal_correlation.py <movie_directory> [--max-images N]

Author: Simon BECKER
License: GNU General Public License v3.0
"""

import os
import sys

# On the development machine nvcc does not compile: CuPy reductions going through CUB fail.
# Disable them (see CLAUDE.md), before importing cupy.
os.environ.setdefault("CUPY_ACCELERATORS", "")

import cupy as cp
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "code_locate"))
from traitement_holo import calc_holo_moyen      # Locate's mean function

EXTENSIONS = ("bmp", "tif", "tiff", "png")
N_LAGS = 40                           # lags requested, in geometric progression
PAIRS_PER_LAG = 20                    # image pairs (t, t + tau) averaged for each lag
TRAJECTORY_POINTS = 1000              # at most this many images for the background trajectory


# =================================================================================================
# 1. reading the movie
# =================================================================================================
def list_movie(directory):
    """Sorted paths of the images of the directory, with the most frequent extension."""
    files = sorted(os.listdir(directory))
    count = {ext: sum(f.lower().endswith("." + ext) for f in files) for ext in EXTENSIONS}
    ext = max(count, key=count.get)
    if count[ext] == 0:
        raise ValueError("no image ({}) in {}".format(", ".join(EXTENSIONS), directory))
    return [os.path.join(directory, f) for f in files if f.lower().endswith("." + ext)]


def load_movie(paths, progress=None):
    """All images in a stack (T, Y, X), in their original type (uint8 for a BMP).
    progress: function (i, n) called after each image."""
    first = np.asarray(Image.open(paths[0]))
    if first.ndim != 2:
        raise ValueError("{} is not a grayscale image".format(paths[0]))
    stack = np.empty((len(paths),) + first.shape, dtype=first.dtype)
    for i, path in enumerate(paths):
        image = np.asarray(Image.open(path))
        if image.shape != first.shape:
            raise ValueError("{} is {}, the first image {}".format(os.path.basename(path), image.shape, first.shape))
        stack[i] = image
        if progress is not None:
            progress(i + 1, len(paths))
    return stack


def mean_hologram(paths, progress=None):
    """Step 1: arithmetic mean of the whole movie, with Locate's function."""
    mean, _, _ = calc_holo_moyen(paths, type_moyenne="arithmetique", progress_callback=progress)
    return mean


class MovieOnDisk:
    """A movie read image by image from disk, instead of a stack in memory: movie[t] and movie.shape
    are all temporal_correlation() needs. Used for cleaned movies (float TIF), too large for memory
    (4 MB per image)."""

    def __init__(self, paths):
        self.paths = paths
        first = np.asarray(Image.open(paths[0]))
        self.shape = (len(paths),) + first.shape

    def __getitem__(self, t):
        return np.asarray(Image.open(self.paths[t]), dtype=np.float32)


# =================================================================================================
# 2. one image, ready to be compared
# =================================================================================================
def fluctuation(stack, t, d_mean):
    """dI(t) = I(t) / M - 1, with its spatial mean subtracted (on the GPU)."""
    d_image = cp.asarray(stack[t], dtype=cp.float32) / d_mean - 1.0
    return d_image - d_image.mean()


def raw_normalised(stack, t):
    """Raw image divided by its spatial mean, minus 1: zero mean, insensitive to a global gain."""
    d_image = cp.asarray(stack[t], dtype=cp.float32)
    return d_image / d_image.mean() - 1.0


# =================================================================================================
# 3. one pair of images
# =================================================================================================
def correlation_and_difference(a, b):
    """Correlation coefficient C and mean squared difference D of two zero-mean images."""
    C = float(cp.sum(a * b)) / np.sqrt(float(cp.sum(a * a)) * float(cp.sum(b * b)))
    D = float(cp.mean((a - b) ** 2))
    return C, D


def cross_correlation_peak(a, b):
    """Height and position (dy, dx in pixels, to a tenth of a pixel) of the peak of the normalised
    cross-correlation of two zero-mean images, computed by FFT. (dy, dx) > 0: image b is shifted
    down and to the right relative to image a."""
    norm = np.sqrt(float(cp.sum(a * a)) * float(cp.sum(b * b)))
    r = cp.fft.ifft2(cp.conj(cp.fft.fft2(a)) * cp.fft.fft2(b)).real / norm
    ny, nx = r.shape
    k = int(cp.argmax(r))
    iy, ix = divmod(k, nx)
    height = float(r[iy, ix])

    def sub_pixel(left, centre, right):        # vertex of the parabola through three points
        denom = left - 2 * centre + right
        return 0.0 if denom == 0 else 0.5 * (left - right) / denom

    dy = iy + sub_pixel(float(r[iy - 1, ix]), height, float(r[(iy + 1) % ny, ix]))
    dx = ix + sub_pixel(float(r[iy, ix - 1]), height, float(r[iy, (ix + 1) % nx]))
    # beyond half the image the shift is negative (the correlation is periodic)
    dy = dy - ny if dy > ny / 2 else dy
    dx = dx - nx if dx > nx / 2 else dx
    return height, dy, dx


# =================================================================================================
# 4. the whole movie
# =================================================================================================
def lags(n_images, number=N_LAGS):
    """Lags tau from 1 to n_images - 1, in geometric progression, rounded, without duplicates
    (fewer than `number` when several values round to the same integer)."""
    return np.unique(np.round(np.geomspace(1, n_images - 1, number)).astype(int))


def temporal_correlation(stack, mean, pairs=PAIRS_PER_LAG, n_lags=N_LAGS, progress=None):
    """C(tau), D(tau) and the cross-correlation peak of the raw images, for each lag.

    For each lag tau, `pairs` start images t, evenly spread over the movie, each compared with
    t + tau; the values are averaged over these pairs. progress(i, n, detail) is called after each
    lag. Returns a dictionary of arrays (one value per lag): tau, C, D, peak, shift_rms (pixels),
    pairs (number of distinct pairs actually used).
    """
    T = stack.shape[0]
    d_mean = cp.asarray(mean, dtype=cp.float32)
    taus = lags(T, n_lags)
    res = {key: np.zeros(len(taus)) for key in ("C", "D", "peak", "shift_rms", "pairs")}
    res["tau"] = taus
    for k, tau in enumerate(taus):
        starts = np.unique(np.linspace(0, T - 1 - tau, pairs).round().astype(int))
        values = []
        for t in starts:
            C, D = correlation_and_difference(fluctuation(stack, t, d_mean), fluctuation(stack, t + tau, d_mean))
            peak, dy, dx = cross_correlation_peak(raw_normalised(stack, t), raw_normalised(stack, t + tau))
            values.append((C, D, peak, dy ** 2 + dx ** 2))
        m = np.mean(values, axis=0)
        res["C"][k], res["D"][k], res["peak"][k] = m[:3]
        res["shift_rms"][k] = np.sqrt(m[3])
        res["pairs"][k] = len(starts)
        if progress is not None:
            progress(k + 1, len(taus), "tau = {}, {} pairs".format(tau, len(starts)))
    return res


def background_trajectory(stack, mean, points=TRAJECTORY_POINTS, progress=None):
    """Displacement (dy, dx) of the fixed pattern of each image relative to the mean hologram, along
    the movie (cross-correlation peak). At most `points` images, evenly spread.
    Returns (t, dy, dx, peak height)."""
    T = stack.shape[0]
    d_m = cp.asarray(mean, dtype=cp.float32)
    d_m = d_m / d_m.mean() - 1.0
    ts = np.unique(np.linspace(0, T - 1, min(points, T)).round().astype(int))
    dy, dx, height = np.zeros(len(ts)), np.zeros(len(ts)), np.zeros(len(ts))
    for k, t in enumerate(ts):
        height[k], dy[k], dx[k] = cross_correlation_peak(d_m, raw_normalised(stack, t))
        if progress is not None:
            progress(k + 1, len(ts))
    return ts, dy, dx, height


# =================================================================================================
# 5. reading the curves
# =================================================================================================
def fit_D(taus, D, pairs, min_pairs=3):
    """Fit D(tau) = D0 + A (1 - exp(-tau / tau_b)) + s tau, on the lags with at least `min_pairs` pairs.

    The three terms:
        D0         white pixel noise: 2 x its variance (present from tau = 1);
        A, tau_b   fast component, which levels off: mostly the bacteria passing by;
        s          slow drift of the background, which does not level off within the movie.
    Bounds of the sliding window derived from them:
        W_min = 3 tau_b      the fast component has finished rising (95 %): a shorter window keeps
                             in the background bacteria that have not had time to leave;
        W_max = D(1) / (2 s) the drift has raised D by the noise variance of one image: a longer
                             window averages a background that has changed too much.
                             None if no drift is visible (s = 0).
    Returns a dictionary (D0, A, tau_b, s, W_min, W_max, model), or None if the fit fails.
    """
    from scipy.optimize import curve_fit

    keep = np.asarray(pairs) >= min_pairs
    x, y = np.asarray(taus, float)[keep], np.asarray(D, float)[keep]
    if len(x) < 5:
        return None

    def model(tau, D0, A, tau_b, s):
        return D0 + A * (1 - np.exp(-tau / tau_b)) + s * tau

    p0 = (0.8 * y[0], max(y.max() - y[0], 1e-12), 5.0, 0.0)
    try:
        (D0, A, tau_b, s), _ = curve_fit(model, x, y, p0=p0, bounds=(0, np.inf), sigma=y, maxfev=20000)
    except RuntimeError:
        return None
    W_max = D[0] / (2 * s) if s > 0 else None
    return dict(D0=D0, A=A, tau_b=tau_b, s=s, W_min=3 * tau_b, W_max=W_max, model=model)


def characteristic_time(taus, C):
    """tau_c: first lag where C has dropped to C(1) / e, interpolated on a log scale.
    None if C does not drop that far within the movie."""
    target = C[0] / np.e
    for k in range(1, len(taus)):
        if C[k] <= target:
            # linear interpolation in log(tau) between the two points around the target
            f = (C[k - 1] - target) / (C[k - 1] - C[k])
            return float(np.exp(np.log(taus[k - 1]) + f * (np.log(taus[k]) - np.log(taus[k - 1]))))
    return None


def summary(res, trajectory=None):
    """Text with the main figures."""
    lines = []
    fit = fit_D(res["tau"], res["D"], res["pairs"])
    lines.append("D: D(1) = {:.2e}, D(max) = {:.2e} ; white noise sigma = {:.4f}".format(
        res["D"][0], res["D"][-1], np.sqrt(res["D"][0] / 2)))
    if fit is None:
        lines.append("fit of D: failed (too few lags)")
    else:
        lines.append("fit of D: fast component tau_b = {:.1f} images, drift s = {:.2e} per image"
                     " -> window between W_min = {:.0f} and W_max = {}".format(
                         fit["tau_b"], fit["s"], fit["W_min"],
                         "{:.0f} images".format(fit["W_max"]) if fit["W_max"] else "(no visible drift: whole movie)"))
    tau_c = characteristic_time(res["tau"], res["C"])
    lines.append("C (biased by the global mean): C(1) = {:.3f}, tau_c = {}".format(
        res["C"][0], "{:.1f} images".format(tau_c) if tau_c else "> {} images (not reached)".format(res["tau"][-1])))
    lines.append("raw cross-correlation peak: {:.4f} at tau = 1, {:.4f} at the largest tau ; rms shift {:.2f} px "
                 "at tau = 1, {:.2f} px at the largest".format(res["peak"][0], res["peak"][-1],
                                                               res["shift_rms"][0], res["shift_rms"][-1]))
    if trajectory is not None:
        _, dy, dx, _ = trajectory
        lines.append("background trajectory: std dy = {:.2f} px, dx = {:.2f} px ; range dy {:.2f} px, "
                     "dx {:.2f} px".format(dy.std(), dx.std(), np.ptp(dy), np.ptp(dx)))
    return "\n".join(lines)


# =================================================================================================
# script usage
# =================================================================================================
if __name__ == "__main__":
    import argparse
    import time

    parser = argparse.ArgumentParser(description="Temporal correlation of the background of a hologram movie.")
    parser.add_argument("directory")
    parser.add_argument("--max-images", type=int, default=0, help="0 = all")
    parser.add_argument("--pairs", type=int, default=PAIRS_PER_LAG)
    parser.add_argument("--lags", type=int, default=N_LAGS)
    a = parser.parse_args()

    t0 = time.time()
    paths = list_movie(a.directory)
    if a.max_images:
        paths = paths[:a.max_images]
    stack = load_movie(paths)
    mean = mean_hologram(paths)
    print("{} images {} loaded, mean computed in {:.0f} s".format(len(paths), stack.shape[1:], time.time() - t0))
    res = temporal_correlation(stack, mean, a.pairs, a.lags)
    traj = background_trajectory(stack, mean)
    print("computed in {:.0f} s".format(time.time() - t0))
    for k in range(len(res["tau"])):
        print("tau {:5d}  D {:.3e}  C {:+.4f}  peak {:.4f}  shift {:.2f} px  pairs {:.0f}".format(
            res["tau"][k], res["D"][k], res["C"][k], res["peak"][k], res["shift_rms"][k], res["pairs"][k]))
    print(summary(res, traj))
