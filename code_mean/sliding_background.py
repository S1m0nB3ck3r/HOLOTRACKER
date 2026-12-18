# -*- coding: utf-8 -*-

"""
Filename: sliding_background.py

Description:
Step 2 of the search for the best mean hologram: one background per image, computed over a sliding
window, or one background for the whole movie, and the movie divided by this background. Computation
only, no interface (the interface is mean_gui.py).

Background of image t: the images from t - W//2 to t + W//2 (window shortened at both ends of the
movie), combined in one of three ways:
    arithmetic     mean;
    logarithmic    exp(mean of the logs), the geometric mean;
    median         median, INTERPOLATED for integer (8-bit) images: the median of integer values is
                   an integer, and these one-grey-level steps (0.4 % of the background) would leave a
                   fixed pattern in the divided movie.
Option `excluded` = number of images removed from the window, centred on t: 0 = none (classic
sliding mean, t included), 1 = image t, 3 = images t - 1 to t + 1, 23 = images t - 11 to t + 11; an
even number is rounded up to the next odd one, like the window. The background of t then does not
contain the moving bacteria of image t itself, which the division would otherwise partly erase. The
background averages W - excluded images.

Choice of W, by cross-validation (validation_curve): for a few images t, background estimated
WITHOUT the images close to t (excluded >= 1), then standard deviation of the residual
I(t) / background - 1 over the whole image. The residual contains the noise and the bacteria of
image t, which do not depend on W, plus the error on the background, which does: too short, the
background is noisy; too long, it has drifted. The minimum of the curve is the suggested window.
The exclusion is essential here: without it, a short window contains the slow bacteria of t, the
division erases them, the residual drops, and the curve would wrongly favour short windows. Excluding
image t alone is not enough: its close neighbours contain almost the same bacteria (on REEL/manip1,
80 images, excluding image t alone suggests W = 5). Exclude what the bacteria need to leave, about
2 W_min + 1 images (W_min from temporal_correlation.fit_D).

No temporal method can tell a truly immobile bacterium from the background.

Global background (global_background): the same three types over all the images at once, with the
same rules (log floor, interpolated median). Locate's traitement_holo.calc_holo_moyen does the
arithmetic and logarithmic means of a whole movie but not the median; it is still the function that
computes the mean hologram of step 1.

Written files (generate_movie), as 32-bit float TIF (traitement_holo.sauver_hologramme), either or
both of:
    <directory>/cleaned/<name>.bmp       8-bit BMP, 128 + 256 x (I(t) / background(t) - 1) (see
                                         encode_8bit): 1 MB per image, readable by any viewer and by
                                         Locate;
    <directory>/cleaned/<name>.tif       or I(t) / background(t) as 32-bit float TIF, WITHOUT the -1:
                                         Locate reads it as is, and its own division by the mean (~1)
                                         then changes nothing;
    <directory>/backgrounds/<name>.tif   background(t), sliding mode;
    <directory>/background.tif           the background, global mode;
and always <directory>/parameters.json, residual_per_image.csv.
Mind the disk space: per image, 1 MB (BMP) or 4 MB (float TIF) for the cleaned movie, 4 MB for a
sliding background.

Script usage:
    python code_mean/sliding_background.py <movie> <output> --window 101 --type median [--excluded 41]
                                           [--save both|cleaned|backgrounds]
    python code_mean/sliding_background.py <movie> <output> --global --type median

Author: Simon BECKER
License: GNU General Public License v3.0
"""

import json
import os

import temporal_correlation as tc           # sets CUPY_ACCELERATORS before importing cupy
import cupy as cp
import numpy as np
import pandas as pd
from PIL import Image

from traitement_holo import sauver_hologramme

TYPES = ("arithmetic", "logarithmic", "median")
LOG_FLOOR = 0.5           # grey level: a pixel at 0 must not give log(0) (see log_image)
BATCH = 64                # images sent to the GPU at once for a sum
MEDIAN_STRIP_ROWS = 64    # image rows sorted at once for a median (see interpolated_median)
# 8-bit BMP of the cleaned movie: grey = BMP_OFFSET + BMP_GAIN x (I / background - 1), i.e. I / background
# from 0.5 to 1.5 over the 256 grey levels (see encode_8bit)
BMP_OFFSET, BMP_GAIN = 128, 256


# =================================================================================================
# building blocks
# =================================================================================================
def log_image(d_images):
    """log of the images, with a floor of half a grey level. calc_holo_moyen clips to the smallest
    positive float, which gives log = -87 for a pixel at 0: a single zero in a 51-image window would
    then divide the background of that pixel by 5."""
    return cp.log(cp.maximum(d_images.astype(cp.float32), LOG_FLOOR))


def interpolated_median(d_stack):
    """Median along time (axis 0) of a stack on the GPU.

    For integer images, median of grouped data: if v is the integer value holding position n/2,
    n_below the number of values < v and n_equal the number of values == v,
        median = v - 1/2 + (n/2 - n_below) / n_equal.
    It varies continuously instead of jumping from one grey level to the next.

    Computed in strips of MEDIAN_STRIP_ROWS image rows: the sort and the comparisons need about three
    times the memory of their input, i.e. 3 GB for a 1001-image window of 1024 x 1024 images if done
    at once. A full GPU does not raise an error on Windows: the driver moves memory to the RAM and the
    computation becomes so slow that it seems frozen."""
    n, ny, nx = d_stack.shape
    median = cp.empty((ny, nx), dtype=cp.float32)
    for y0 in range(0, ny, MEDIAN_STRIP_ROWS):
        strip = d_stack[:, y0:y0 + MEDIAN_STRIP_ROWS]
        ordered = cp.sort(strip, axis=0)
        if not cp.issubdtype(strip.dtype, cp.integer):
            median[y0:y0 + MEDIAN_STRIP_ROWS] = cp.median(ordered, axis=0)
            continue
        v = ordered[n // 2]
        n_below = (strip < v[None]).sum(axis=0, dtype=cp.int32)
        n_equal = (strip == v[None]).sum(axis=0, dtype=cp.int32)
        median[y0:y0 + MEDIAN_STRIP_ROWS] = v.astype(cp.float32) - 0.5 + (n / 2 - n_below) / n_equal
    return median


def half_width(n_images):
    """Half-width g of a block of n_images centred on t (images t - g to t + g): 0 image -> -1 (empty
    block), 1 -> 0 (image t), 2 or 3 -> 1 (t - 1 to t + 1), ...: an even number is rounded up to the
    next odd one."""
    return n_images // 2 if n_images > 0 else -1


def excluded_count(n_images):
    """Number of images actually excluded: n_images rounded up to the next odd number (0 stays 0)."""
    return 2 * half_width(n_images) + 1 if n_images > 0 else 0


def window_indices(t, n_images, window, excluded=0):
    """Images of the window of t: from t - window//2 to t + window//2, within the movie, without the
    `excluded` images centred on t (none if excluded = 0)."""
    h = window // 2
    g = half_width(excluded)
    return [k for k in range(max(0, t - h), min(n_images, t + h + 1)) if abs(k - t) > g]


def background_from_images(stack, indices, background_type):
    """Background (cupy, float32) of the images stack[indices], of one of the three TYPES."""
    if background_type == "median":
        return interpolated_median(cp.asarray(stack[indices]))
    total = None
    for i in range(0, len(indices), BATCH):              # in batches: the GPU does not hold the movie
        d = cp.asarray(stack[indices[i:i + BATCH]])
        d = log_image(d) if background_type == "logarithmic" else d.astype(cp.float32)
        partial = d.sum(axis=0, dtype=cp.float64)
        total = partial if total is None else total + partial
    mean = total / len(indices)
    if background_type == "logarithmic":
        mean = cp.exp(mean)
    return mean.astype(cp.float32)


# =================================================================================================
# sliding backgrounds of the whole movie
# =================================================================================================
def sliding_backgrounds(stack, window, background_type, excluded=0):
    """Generator: (t, background(t) on the GPU) for each image of the movie, in order.

    arithmetic and logarithmic: running sum (the image entering the window is added, the one leaving
    it removed), minus the sum of the excluded zone: two images read per step instead of W.
    median: circular buffer of the W images of the window on the GPU, one image sent per step, one
    sort per image."""
    T = stack.shape[0]
    g = half_width(excluded)          # images t - g to t + g are excluded (none if g = -1)
    if g >= window // 2:
        raise ValueError("window {} too short for {} excluded images: it must be at least {}, to keep one "
                         "image on each side".format(window, excluded, 2 * g + 3))
    if background_type == "median":
        yield from _sliding_medians(stack, window, excluded)
        return

    def value(k):                                      # one image, transformed for the sum
        d = cp.asarray(stack[k])
        return log_image(d).astype(cp.float64) if background_type == "logarithmic" else d.astype(cp.float64)

    h = window // 2
    total, n = None, 0              # sum of the images of the window [t - h, t + h]
    total_ex, n_ex = None, 0        # sum of the excluded images [t - g, t + g]
    for t in range(T):
        if t == 0:
            for k in range(0, min(T, h + 1)):
                total = value(k) if total is None else total + value(k)
                n += 1
            for k in range(0, min(T, g + 1)):
                total_ex = value(k) if total_ex is None else total_ex + value(k)
                n_ex += 1
        else:
            if t + h < T:
                total += value(t + h)
                n += 1
            if t - h - 1 >= 0:
                total -= value(t - h - 1)
                n -= 1
            if g >= 0:
                if t + g < T:
                    total_ex += value(t + g)
                    n_ex += 1
                if t - g - 1 >= 0:
                    total_ex -= value(t - g - 1)
                    n_ex -= 1
        kept = total - total_ex if n_ex else total
        mean = kept / (n - n_ex)
        if background_type == "logarithmic":
            mean = cp.exp(mean)
        yield t, mean.astype(cp.float32)


def _sliding_medians(stack, window, excluded):
    T, ny, nx = stack.shape
    size = min(window, T)
    buffer = cp.empty((size, ny, nx), dtype=stack.dtype)   # image k is stored in slot k % size
    loaded = -1                                            # last image sent to the GPU
    for t in range(T):
        indices = window_indices(t, T, window, excluded)
        while loaded < min(T - 1, t + window // 2):
            loaded += 1
            buffer[loaded % size] = cp.asarray(stack[loaded])
        yield t, interpolated_median(buffer[[k % size for k in indices]])


# =================================================================================================
# choosing the window: cross-validation
# =================================================================================================
def windows_to_test(n_images, excluded, number=15, max_window=None):
    """Windows from the excluded block + 2 (at least one image on each side) to the length of the movie,
    in geometric progression, odd."""
    w_min = 2 * max(half_width(excluded), 0) + 3
    w_max = min(max_window or n_images, n_images)
    return np.unique(np.round(np.geomspace(w_min, max(w_max, w_min), number)).astype(int) // 2 * 2 + 1)


def validation_curve(stack, windows, background_type, excluded, n_images=12, progress=None):
    """Mean (quadratic) standard deviation of the residual I(t) / background(t) - 1 over the image,
    for each window, the background of t being estimated without the `excluded` images centred on t.
    Returns (windows, deviations)."""
    if excluded < 1:
        raise ValueError("cross-validation needs at least image t excluded (see the module docstring)")
    T = stack.shape[0]
    ts = np.unique(np.linspace(0, T - 1, n_images).round().astype(int))
    deviations = []
    for i, w in enumerate(windows):
        squares = []
        for j, t in enumerate(ts):
            indices = window_indices(t, T, int(w), excluded)
            if indices:
                background = background_from_images(stack, indices, background_type)
                residual = cp.asarray(stack[t], dtype=cp.float32) / background - 1
                squares.append(float(cp.std(residual)) ** 2)
            if progress is not None:      # after each image: a median over a long window takes seconds
                progress(i * len(ts) + j + 1, len(windows) * len(ts),
                         "window {} / {}: W = {}, image {} / {}".format(i + 1, len(windows), int(w), j + 1, len(ts)))
        deviations.append(np.sqrt(np.mean(squares)))
    return np.asarray(windows), np.asarray(deviations)


# =================================================================================================
# global background: one background for the whole movie
# =================================================================================================
def global_background(stack, background_type):
    """Background (cupy, float32) of all the images of the stack, of one of the three TYPES: the same
    rules as the sliding backgrounds (log floor, interpolated median).

    arithmetic and logarithmic: sums in batches of BATCH images. median: in strips of
    MEDIAN_STRIP_ROWS rows sent to the GPU one at a time, since the whole movie does not fit in it
    (3 GB for 3000 images of 1024 x 1024 pixels in 8 bits)."""
    T, ny, nx = stack.shape
    if background_type != "median":
        return background_from_images(stack, list(range(T)), background_type)
    median = cp.empty((ny, nx), dtype=cp.float32)
    for y0 in range(0, ny, MEDIAN_STRIP_ROWS):
        median[y0:y0 + MEDIAN_STRIP_ROWS] = interpolated_median(cp.asarray(stack[:, y0:y0 + MEDIAN_STRIP_ROWS]))
    return median


# =================================================================================================
# 8-bit cleaned movie
# =================================================================================================
def encode_8bit(d_cleaned):
    """I / background (cupy) as 8 bits: BMP_OFFSET + BMP_GAIN x (I / background - 1), rounded and clipped
    to 0..255. Returns (uint8 numpy image, number of clipped pixels).

    Why this scale (measured on REEL/manip1, 3 and 10): I / background - 1 has a standard deviation of
    0.019 to 0.023 and stays within +/- 0.13 for 99.8 % of the pixels. With a gain of 256 the grey step
    is 0.0039: the rounding adds 0.05 to 0.06 sigma of noise (0.3 % of the noise variance), twice finer
    than the 8-bit raw images themselves, and about one pixel per image is clipped. Locate is not
    affected by the gain: it propagates I / mean linearly, its high-pass removes the constant, and the
    local MAD threshold is counted in sigmas."""
    grey = cp.rint(BMP_OFFSET + BMP_GAIN * (d_cleaned - 1))
    clipped = int(cp.sum((grey < 0) | (grey > 255), dtype=cp.int64))
    return cp.asnumpy(cp.clip(grey, 0, 255).astype(cp.uint8)), clipped


class CleanedMovie:
    """Cleaned movie read back from disk as I / background, whatever its format (8-bit BMP decoded with
    BMP_OFFSET and BMP_GAIN, or float TIF): movie[t] and movie.shape, as temporal_correlation() needs."""

    def __init__(self, paths):
        self.paths = paths
        self.shape = (len(paths),) + np.asarray(Image.open(paths[0])).shape

    def __getitem__(self, t):
        image = np.asarray(Image.open(self.paths[t]), dtype=np.float32)
        if self.paths[t].lower().endswith(".bmp"):
            image = 1 + (image - BMP_OFFSET) / BMP_GAIN
        return image


# =================================================================================================
# generating the movies
# =================================================================================================
def generate_movie(stack, paths, directory, background_type, mode="sliding", window=None, excluded=0,
                   save_cleaned=True, save_backgrounds=True, cleaned_format="bmp", progress=None):
    """Divide every image of the stack by its background and write what is asked (see the module
    docstring).

    mode "global": one background for all the images (global_background), written once as
    background.tif; mode "sliding": one background per image (sliding_backgrounds, with `window` and
    `excluded`), written in backgrounds/; the backgrounds are always 32-bit float TIF. In both modes,
    the cleaned movie I(t) / background(t) goes to cleaned/, as 8-bit BMP (cleaned_format "bmp", see
    encode_8bit) or 32-bit float TIF ("tif"), and the standard deviation of the residual of every image, with the generated background
    and with the arithmetic mean of the stack, to residual_per_image.csv.
    Returns (DataFrame of the deviations, paths of the cleaned images, empty if not saved)."""
    if not (save_cleaned or save_backgrounds):
        raise ValueError("nothing to save: choose the cleaned movie, the background(s), or both")
    if cleaned_format not in ("bmp", "tif"):
        raise ValueError("cleaned_format must be 'bmp' or 'tif', not '{}'".format(cleaned_format))
    T = stack.shape[0]
    os.makedirs(directory, exist_ok=True)
    d_mean = global_background(stack, "arithmetic")
    if mode == "global":
        d_global = global_background(stack, background_type)
        if save_backgrounds:
            sauver_hologramme(cp.asnumpy(d_global), os.path.join(directory, "background.tif"))
        backgrounds = ((t, d_global) for t in range(T))
    elif mode == "sliding":
        backgrounds = sliding_backgrounds(stack, window, background_type, excluded)
    else:
        raise ValueError("mode must be 'global' or 'sliding', not '{}'".format(mode))

    outputs, rows, clipped = [], [], []
    if save_cleaned:
        os.makedirs(os.path.join(directory, "cleaned"), exist_ok=True)
    for t, d_background in backgrounds:
        d_image = cp.asarray(stack[t], dtype=cp.float32)
        d_cleaned = d_image / d_background
        name = os.path.splitext(os.path.basename(paths[t]))[0]
        if save_cleaned and cleaned_format == "bmp":
            image, n_clipped = encode_8bit(d_cleaned)
            clipped.append(n_clipped)
            outputs.append(os.path.join(directory, "cleaned", name + ".bmp"))
            Image.fromarray(image).save(outputs[-1])
        elif save_cleaned:
            outputs.append(sauver_hologramme(cp.asnumpy(d_cleaned), os.path.join(directory, "cleaned", name + ".tif")))
        if save_backgrounds and mode == "sliding":
            sauver_hologramme(cp.asnumpy(d_background), os.path.join(directory, "backgrounds", name + ".tif"))
        rows.append(dict(image=t, file=os.path.basename(paths[t]),
                         std_generated_background=float(cp.std(d_cleaned)),
                         std_global_mean=float(cp.std(d_image / d_mean))))
        if progress is not None:
            progress(t + 1, T)
    deviations = pd.DataFrame(rows)
    deviations.to_csv(os.path.join(directory, "residual_per_image.csv"), index=False)

    parameters = dict(movie=os.path.dirname(paths[0]), first_file=os.path.basename(paths[0]),
                      last_file=os.path.basename(paths[-1]), images=T, mode=mode, type=background_type)
    if mode == "sliding":
        parameters.update(window=int(window), excluded=excluded_count(int(excluded)))
    parameters.update(saved=[name for name, kept in (("cleaned", save_cleaned), ("background(s)", save_backgrounds))
                             if kept],
                      cleaned=("I(t) / background(t), without the -1, as 32-bit float TIF" if cleaned_format == "tif"
                               else "8-bit BMP: grey = {} + {} x (I(t) / background(t) - 1), rounded, clipped to 0..255; "
                                    "I / background = 1 + (grey - {}) / {}".format(BMP_OFFSET, BMP_GAIN, BMP_OFFSET, BMP_GAIN)),
                      generator="code_mean/sliding_background.py")
    if clipped:
        parameters.update(clipped_pixels_total=int(sum(clipped)), clipped_pixels_max_per_image=int(max(clipped)))
    with open(os.path.join(directory, "parameters.json"), "w", encoding="utf-8") as f:
        json.dump(parameters, f, indent=2, ensure_ascii=False)
    return deviations, outputs


# =================================================================================================
# script usage
# =================================================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Movie divided by a sliding or global background.")
    parser.add_argument("movie")
    parser.add_argument("output")
    parser.add_argument("--global", dest="global_mode", action="store_true", help="one background for the movie")
    parser.add_argument("--window", type=int, help="sliding window (required without --global)")
    parser.add_argument("--type", choices=TYPES, default="arithmetic")
    parser.add_argument("--excluded", type=int, default=0, help="images excluded around t (0 = none)")
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--save", choices=("both", "cleaned", "backgrounds"), default="both")
    parser.add_argument("--format", choices=("bmp", "tif"), default="bmp", help="format of the cleaned movie")
    a = parser.parse_args()
    paths = tc.list_movie(a.movie)
    if a.max_images:
        paths = paths[:a.max_images]
    if not a.global_mode and not a.window:
        parser.error("--window is required for a sliding background")
    stack = tc.load_movie(paths)
    deviations, _ = generate_movie(stack, paths, a.output, a.type, "global" if a.global_mode else "sliding",
                                   a.window, a.excluded, save_cleaned=a.save != "backgrounds",
                                   save_backgrounds=a.save != "cleaned", cleaned_format=a.format)
    print(deviations[["std_generated_background", "std_global_mean"]].describe().round(5))
