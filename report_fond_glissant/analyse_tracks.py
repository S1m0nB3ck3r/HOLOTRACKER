# -*- coding: utf-8 -*-
"""
Locate + Link on a real movie without ground truth: which background, which threshold K.

For each background (one directory of locate_K*.csv written by locate_scan_K.py) and each K,
the detections are linked by trackpy with the settings of Link (search range 5 um on each axis,
in metres) and judged by their persistence in time, as in utils/comparer_methodes_film.py:
a bacterium is found again in the next image, a noise peak is not.

    persistent        detections that belong to a trajectory of at least MIN_LENGTH images
    chance            the same, after a random translation of every image (wrapped around the
                      field): the links that noise and crowding make by chance at this density
    corrected         persistent - chance, per image: an estimate of the real objects followed
    medium            detections in trajectories of MIN_LENGTH to LONG - 1 images
    long              detections in trajectories of at least LONG images, split into immobile
                      (radius of gyration in XY below IMMOBILE_RG) and mobile. Persistence alone
                      does not tell a bacterium from a residue of the background: a residue
                      that drifts slowly is found again in the next image too, at the same place

One difference with Link: on these movies (150 to 900 detections per image in 3D), trackpy
gives up somewhere in the movie for most K (SubnetOversizeException: too many candidates for one
particle), and Link would stop with that error. The adaptive search of trackpy is therefore on,
for every K and both backgrounds: where a group of candidates is too large, the search range is
reduced there only, by steps of ADAPTIVE_STEP, down to ADAPTIVE_STOP at most.

The best K of a background is the one that maximises the corrected persistent detections per
image: below it, the noise adds more chance links than real objects.

Usage:
    python report_fond_glissant/analyse_tracks.py <results directory> <background> [<background> ...]
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import trackpy as tp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from code_link import processor  # noqa: E402

SEARCH_RANGE = 5e-6        # m, as utils/comparer_methodes_film.py and the default of Link
MEMORY = 1                 # images
MIN_LENGTH = 3             # images: a credible trajectory
LONG = 20                  # images
IMMOBILE_RG = 0.5e-6       # m, radius of gyration in XY of an immobile object
FIELD = 1024 * 7e-6 / 40   # m, width of the field (179.2 um)
ADAPTIVE_STOP = 1e-6       # m
ADAPTIVE_STEP = 0.9
SEED = 1


def link(detections):
    """detections: frame, x, y, z (m). Returns them with a 'particle' column."""
    tp.quiet()
    return tp.link(detections[["frame", "x", "y", "z"]], (SEARCH_RANGE,) * 3, memory=MEMORY,
                   pos_columns=["x", "y", "z"], t_column="frame",
                   adaptive_stop=ADAPTIVE_STOP, adaptive_step=ADAPTIVE_STEP)


def shuffled(detections, rng):
    """Every image translated by its own random XY offset, wrapped around the field."""
    out = detections.copy()
    frames = out["frame"].unique()
    shift = dict(zip(frames, rng.uniform(0, FIELD, (len(frames), 2))))
    offsets = np.array([shift[f] for f in out["frame"]])
    out["x"] = (out["x"] + offsets[:, 0]) % FIELD
    out["y"] = (out["y"] + offsets[:, 1]) % FIELD
    return out


def persistent(linked):
    lengths = linked.groupby("particle")["frame"].transform("size")
    return lengths >= MIN_LENGTH


def track_table(linked):
    """One row per trajectory: length (detections), XY radius of gyration, median XY step per
    image, mean and spread of Z (um), and the class: short (< MIN_LENGTH), medium, or long
    (>= LONG) mobile / immobile (XY radius of gyration below IMMOBILE_RG)."""
    d = linked.sort_values(["particle", "frame"]).copy()
    for c in ("x", "y", "z"):
        d[c] = d[c] * 1e6
    d["x2"], d["y2"] = d["x"] ** 2, d["y"] ** 2
    same = d["particle"].values[1:] == d["particle"].values[:-1]
    step = np.hypot(np.diff(d["x"].values), np.diff(d["y"].values)) / np.maximum(np.diff(d["frame"].values), 1)
    d["step"] = np.append(np.where(same, step, np.nan), np.nan)
    g = d.groupby("particle")
    t = pd.DataFrame({"length": g.size(), "z_um": g["z"].mean(), "z_std_um": g["z"].std(),
                      "step_um": g["step"].median()})
    rg2 = g["x2"].mean() - g["x"].mean() ** 2 + g["y2"].mean() - g["y"].mean() ** 2
    t["rg_um"] = np.sqrt(np.maximum(rg2, 0))
    t["class"] = np.where(t["length"] < MIN_LENGTH, "short",
                          np.where(t["length"] < LONG, "medium",
                                   np.where(t["rg_um"] < IMMOBILE_RG * 1e6, "long immobile", "long mobile")))
    return t


def analyse(csv, rng):
    detections = processor.load_localisation_csv(csv)
    n_images = detections["frame"].nunique()
    linked = link(detections)
    chance = link(shuffled(detections, rng))
    keep = persistent(linked)
    tracks = track_table(linked)
    per_class = tracks.groupby("class")["length"].sum() / n_images
    mobile = tracks[tracks["class"] == "long mobile"]
    return linked, tracks, dict(
        detections_per_image=len(detections) / n_images,
        persistence=keep.mean(),
        persistent_per_image=keep.sum() / n_images,
        chance_per_image=persistent(chance).sum() / n_images,
        corrected_per_image=(keep.sum() - persistent(chance).sum()) / n_images,
        medium_per_image=per_class.get("medium", 0.0),
        long_mobile_per_image=per_class.get("long mobile", 0.0),
        long_immobile_per_image=per_class.get("long immobile", 0.0),
        long_mobile_tracks=len(mobile),
        long_immobile_tracks=int((tracks["class"] == "long immobile").sum()),
        mobile_length_median=float(mobile["length"].median()) if len(mobile) else np.nan,
        mobile_step_um_median=float(mobile["step_um"].median()) if len(mobile) else np.nan)


def main():
    results, backgrounds = sys.argv[1], sys.argv[2:]
    rows = []
    for background in backgrounds:
        files = glob.glob(os.path.join(results, background, "locate_K*.csv"))
        for csv in sorted(files, key=lambda f: float(re.search(r"K([\d.]+)\.csv", f).group(1))):
            K = float(re.search(r"K([\d.]+)\.csv", csv).group(1))
            linked, tracks, row = analyse(csv, np.random.default_rng(SEED))
            linked.to_csv(os.path.join(results, background, "linked_K{:g}.csv".format(K)), index=False)
            tracks.to_csv(os.path.join(results, background, "tracks_K{:g}.csv".format(K)))
            rows.append(dict(background=background, K=K, **row))
            print(pd.DataFrame([rows[-1]]).round(3).to_string(index=False, header=len(rows) == 1), flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(results, "scan_K.csv"), index=False)
    print("\nbest K (maximum of the corrected persistent detections per image):")
    for background, group in table.groupby("background"):
        best = group.loc[group["corrected_per_image"].idxmax()]
        print("  {}: K = {:g}, {:.1f} corrected per image, persistence {:.3f}".format(
            background, best["K"], best["corrected_per_image"], best["persistence"]))


if __name__ == "__main__":
    main()
