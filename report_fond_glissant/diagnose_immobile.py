# -*- coding: utf-8 -*-
"""
What are the objects that only one background sees? (after analyse_tracks.py)

1. Immobile trajectories of background A (at least MIN_IMMOBILE images): in each of their
   images, is there a detection of background B closer than NEAR in XY? Given by time since the
   start and before the end of the trajectory. A bacterium that stops is seen by a sliding
   median of W images during about W / 2 images, then fades as it enters the background; an
   object that background B never sees, from the first image on, is not a bacterium that stopped.

2. Long mobile trajectories mostly seen by one background only (more than half of their
   detections unmatched in the other): speed, radius of gyration, length and depth, compared
   with all long mobile trajectories.

Usage:
    python report_fond_glissant/diagnose_immobile.py <results directory> <background A> <background B> <K>
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_backgrounds as cb  # noqa: E402

NEAR = 3e-6           # m, in XY
MIN_IMMOBILE = 60     # images
BINS = [0, 10, 20, 40, 60, 100, 200, 2000]


def fading(results, name_a, name_b, K):
    a, b = cb.load(results, name_a, K), cb.load(results, name_b, K)
    tracks = pd.read_csv(os.path.join(results, name_a, "tracks_K{:g}.csv".format(K)), index_col="particle")
    immobile = tracks[tracks["class"] == "long immobile"]
    print("{}: {} immobile trajectories; length 25/50/75/90 %: {}; Z 10/50/90 % (um): {}".format(
        name_a, len(immobile), immobile["length"].quantile([.25, .5, .75, .9]).values,
        immobile["z_um"].quantile([.1, .5, .9]).round(1).values))
    frames_b = dict(tuple(b.groupby("frame")))
    seen = {"start": np.zeros(len(BINS) - 1), "end": np.zeros(len(BINS) - 1)}
    total = {"start": np.zeros(len(BINS) - 1), "end": np.zeros(len(BINS) - 1)}
    long_ones = immobile[immobile["length"] >= MIN_IMMOBILE].index
    for particle in long_ones:
        track = a[a["particle"] == particle]
        first, last = track["frame"].min(), track["frame"].max()
        for _, d in track.iterrows():
            other = frames_b.get(d["frame"])
            hit = other is not None and bool((np.hypot(other["x"] - d["x"], other["y"] - d["y"]) < NEAR).any())
            for key, age in (("start", d["frame"] - first), ("end", last - d["frame"])):
                k = np.searchsorted(BINS, age, side="right") - 1
                seen[key][k] += hit
                total[key][k] += 1
    print("share of their detections that {} sees too ({} trajectories of at least {} images):".format(
        name_b, len(long_ones), MIN_IMMOBILE))
    for key, text in (("start", "images since the start"), ("end", "images before the end")):
        print("  " + text + ": " + ", ".join("{}-{}: {:.2f}".format(BINS[i], BINS[i + 1], seen[key][i] / max(total[key][i], 1))
                                             for i in range(len(BINS) - 1)))


def mobile_only(results, name_a, name_b, K):
    a, b = cb.load(results, name_a, K), cb.load(results, name_b, K)
    only = dict(zip((name_a, name_b), cb.unmatched(a, b)))
    for name in (name_a, name_b):
        tracks = pd.read_csv(os.path.join(results, name, "tracks_K{:g}.csv".format(K)), index_col="particle")
        mobile = tracks[tracks["class"] == "long mobile"]
        own = only[name][only[name]["class"] == "long mobile"].groupby("particle").size()
        mostly = own[own / mobile.loc[own.index, "length"] > 0.5].index
        print("{}: {} long mobile trajectories, {} of them seen by this background only (> 50 %)".format(
            name, len(mobile), len(mostly)))
        for label, t in (("all", mobile), ("own", mobile.loc[mostly])):
            print("   {:4}: step {:.2f} um/image, radius of gyration {:.2f} um, length {:.0f}, Z 10/50/90 % {} um".format(
                label, t["step_um"].median(), t["rg_um"].median(), t["length"].median(),
                np.percentile(t["z_um"], [10, 50, 90]).round(0)))


if __name__ == "__main__":
    results, name_a, name_b, K = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
    fading(results, name_a, name_b, K)
    print()
    mobile_only(results, name_a, name_b, K)
