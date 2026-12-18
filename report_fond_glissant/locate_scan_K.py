# -*- coding: utf-8 -*-
"""
Locate on a whole movie for several thresholds K at once.

The pipeline is the one of code_locate/script_localisation_pipeline_local_MAD_CCL.py (the GUI
pipeline), with the same default settings except the depth range (10 to 119.5 um). Only the threshold depends on K: the propagation,
the focus volume and the median / MAD of the cells are computed once per image, then the
volume is thresholded and labelled for each K. One CSV per K, in the format of Locate, so
that Link reads it as is.

One difference with Locate: the movies of this study are already divided by their background
(code_mean, 8-bit BMP), so they are NOT divided again by their mean. Each image is only decoded
to I / background = 1 + (grey - 128) / 256, as code_mean/sliding_background.CleanedMovie does.

Usage:
    python report_fond_glissant/locate_scan_K.py <movie directory> <output directory>
           [--K 10 15 20 25] [--max-images N]
"""
import argparse
import os
import sys
import time

import cupy as cp
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code_locate"))
from traitement_holo import lister_images, read_image  # noqa: E402
import propagation as propag  # noqa: E402
import focus  # noqa: E402
from focus import Focus_type  # noqa: E402
from CCL3D import mailles_fond_mad, calc_threshold_local, CCL3D, CCA_CUDA_float, type_threshold  # noqa: E402

# settings of script_localisation_pipeline_local_MAD_CCL.py (and of the GUI)
WAVELENGTH = 660e-9 / 1.33
MAGNIFICATION = 40.0
NX = NY = 1024
PIXEL = 7e-6
N_PLANES = 220             # 10 to 119.5 um: the objects of manip3 are between about 10 and 120 um
DX = DY = PIXEL / MAGNIFICATION
DZ = 0.5e-6
Z_START = 10e-6           # m, first reconstructed plane
HIGH_PASS, LOW_PASS = 15, 0
FOCUS = Focus_type.SUM_OF_VARIANCE
SUM_SIZE = 9
CELL_XY, CELL_Z, STEP_Z, STEP_XY = 64, 25, 5, 4
CONNECTIVITY = 26
BMP_OFFSET, BMP_GAIN = 128, 256     # encoding of code_mean: grey = 128 + 256 x (I / background - 1)
COLUMNS = ['HOLOGRAM NUMBER', 'OBJECT NUMBER', 'X POSITION (m)', 'Y POSITION (m)',
           'Z POSITION (m)', 'NUMBER OF VOXEL']


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("movie")
    parser.add_argument("output")
    parser.add_argument("--K", type=float, nargs="+", default=[10, 12, 15, 18, 21, 25, 30, 40])
    parser.add_argument("--max-images", type=int, default=0)
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)

    paths = lister_images(args.movie, "bmp")
    if args.max_images > 0:
        paths = paths[:args.max_images]

    csv = {K: os.path.join(args.output, "locate_K{:g}.csv".format(K)) for K in args.K}
    for path in csv.values():
        if os.path.exists(path):
            os.remove(path)

    # GPU buffers, as in the script
    d_fft_holo = cp.zeros((NY, NX), dtype=cp.complex64)
    d_fft_holo_filtered = cp.zeros((NY, NX), dtype=cp.complex64)
    d_fft_holo_propag = cp.zeros((NY, NX), dtype=cp.complex64)
    d_holo_filtered = cp.zeros((NY, NX), dtype=cp.float32)
    d_holo_propag = cp.zeros((NY, NX), dtype=cp.complex64)
    d_kernel = cp.zeros((NY, NX), dtype=cp.complex64)
    d_volume = cp.zeros((N_PLANES, NY, NX), dtype=cp.float32)
    d_binary = cp.zeros((N_PLANES, NY, NX), dtype=cp.bool_)

    for i, path in enumerate(paths, start=1):
        start = time.perf_counter()
        # already divided by its background: decoded, not divided again
        grey = read_image(path, NX, NY).astype(np.float32)     # uint8: convert before subtracting
        d_holo = cp.asarray(1 + (grey - BMP_OFFSET) / BMP_GAIN)
        propag.volume_propag_angular_spectrum_to_module(
            d_holo, d_fft_holo, d_fft_holo_filtered, d_kernel, d_holo_filtered, d_fft_holo_propag,
            d_holo_propag, d_volume, WAVELENGTH, MAGNIFICATION, PIXEL, NX, NY,
            Z_START, DZ, N_PLANES, HIGH_PASS, LOW_PASS)
        focus.focus(d_volume, d_volume, SUM_SIZE, FOCUS)
        infos = mailles_fond_mad(d_volume, args.K[0], CELL_XY, CELL_Z, STEP_Z, STEP_XY)
        counts = []
        for K in args.K:
            # only the threshold of the cells depends on K: median + K x 1.4826 x MAD
            infos['seuil_mailles'] = infos['fond'] + cp.float32(K) * infos['sigma']
            d_threshold, _ = calc_threshold_local(d_volume, K, CELL_XY, CELL_Z, infos=infos)
            d_labels, n_labels = CCL3D(d_binary, d_volume, type_threshold.THRESHOLD, d_threshold,
                                       CONNECTIVITY)
            del d_threshold
            cp.get_default_memory_pool().free_all_blocks()
            features = CCA_CUDA_float(d_labels, d_volume, n_labels, i, NX, NY, N_PLANES,
                                      DX, DY, DZ, z_offset=Z_START)
            del d_labels
            cp.get_default_memory_pool().free_all_blocks()
            pd.DataFrame({
                'HOLOGRAM NUMBER': features[:, 0].astype(np.int64),
                'OBJECT NUMBER': np.arange(1, len(features) + 1),
                'X POSITION (m)': features[:, 1],
                'Y POSITION (m)': features[:, 2],
                'Z POSITION (m)': features[:, 3],
                'NUMBER OF VOXEL': features[:, 4].astype(np.int64)}).to_csv(
                csv[K], mode='a', index=False, header=not os.path.exists(csv[K]), columns=COLUMNS)
            counts.append(len(features))
        print("image {} / {}: {} objects for K = {}, {:.2f} s".format(
            i, len(paths), counts, [float(K) for K in args.K], time.perf_counter() - start), flush=True)


if __name__ == "__main__":
    main()
