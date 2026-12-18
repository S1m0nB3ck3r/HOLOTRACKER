# -*- coding: utf-8 -*-
"""
Choose K on a few images: the lowest K that leaves few small residues.

Input: directories written by locate_scan_K.py on a few images spread over each movie (for
example one image in 55, hard links in a scratch directory). For each K, the components are
counted by size (NUMBER OF VOXEL), and the small ones (at most SMALL voxels) are split into
those next to a larger object (closer than NEXT_TO in XY: fragments of that object along Z)
and isolated ones (noise).

Usage:
    python report_fond_glissant/choose_K.py <output CSV> <name>=<directory> [<name>=<directory> ...]
"""
import glob
import os
import re
import sys

import pandas as pd
from scipy.spatial import cKDTree

SMALL = 5          # voxels
LARGE = 30         # voxels
NEXT_TO = 3e-6     # m, in XY


def table(name, directory):
    rows = []
    for csv in glob.glob(os.path.join(directory, "locate_K*.csv")):
        K = float(re.search(r"K([\d.]+)\.csv", csv).group(1))
        d = pd.read_csv(csv)
        n = d["HOLOGRAM NUMBER"].nunique()
        v = d["NUMBER OF VOXEL"]
        next_to = 0
        for _, image in d.groupby("HOLOGRAM NUMBER"):
            small = image[image["NUMBER OF VOXEL"] <= SMALL]
            large = image[image["NUMBER OF VOXEL"] > LARGE]
            if len(small) and len(large):
                distance, _ = cKDTree(large[["X POSITION (m)", "Y POSITION (m)"]].values).query(
                    small[["X POSITION (m)", "Y POSITION (m)"]].values)
                next_to += int((distance < NEXT_TO).sum())
        n_small = int((v <= SMALL).sum())
        rows.append({"background": name, "K": K, "images": n, "detections_per_image": len(d) / n,
                     "small_per_image": n_small / n,
                     "small_isolated_per_image": (n_small - next_to) / n,
                     "6_to_30_voxels_per_image": ((v > SMALL) & (v <= LARGE)).sum() / n,
                     "31_to_100_voxels_per_image": ((v > LARGE) & (v <= 100)).sum() / n,
                     "over_100_voxels_per_image": (v > 100).sum() / n,
                     "median_voxels": float(v.median())})
    return pd.DataFrame(rows).sort_values("K")


def main():
    out = pd.concat([table(*arg.split("=", 1)) for arg in sys.argv[2:]])
    out.to_csv(sys.argv[1], index=False)
    pd.set_option("display.width", 250)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
