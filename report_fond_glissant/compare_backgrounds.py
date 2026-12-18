# -*- coding: utf-8 -*-
"""
Compare two backgrounds object by object, for each K, after analyse_tracks.py.

1. Satellites: share of the detections that have another detection of the same image closer
   than SATELLITE_XY in XY (any Z). A bacterium reconstructed in 3D has side lobes and is
   stretched along Z; when K goes down, these become separate components that move with the
   bacterium and are linked into trajectories of their own.

   XY groups: in each image, the detections linked by this XY distance form groups; their number
   is closer to the number of objects than the number of detections, since one object gives
   several detections stacked along Z.

2. Matching: in each image, the detections of the two backgrounds are paired one to one
   (nearest first) closer than MATCH_3D. Each unpaired detection is classed by the trajectory
   it belongs to in its own background (short, medium, long mobile, long immobile; see
   analyse_tracks.py), which tells what one background sees and the other does not.

Usage:
    python report_fond_glissant/compare_backgrounds.py <results directory> <background A> <background B>
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

SATELLITE_XY = 3e-6     # m
MATCH_3D = 3e-6         # m: the Z error of an object is a few tenths of a micrometre, its Z extent several
EDGE = 1e-6            # m: detections closer than this to the first plane sit on the edge of the volume
Z_BINS = [10, 20, 40, 60, 80, 100, 120]   # um
CLASSES = ["short", "medium", "long mobile", "long immobile"]


def load(results, background, K):
    name = os.path.join(results, background, "{}_K{:g}.csv")
    linked = pd.read_csv(name.format("linked", K))
    tracks = pd.read_csv(name.format("tracks", K), index_col="particle")
    linked["class"] = tracks.loc[linked["particle"], "class"].values
    return linked


def satellite_share(linked):
    near = 0
    for _, image in linked.groupby("frame"):
        if len(image) > 1:
            d, _ = cKDTree(image[["x", "y"]].values).query(image[["x", "y"]].values, k=2)
            near += int((d[:, 1] < SATELLITE_XY).sum())
    return near / len(linked)


def xy_groups_per_image(linked):
    groups = []
    for _, image in linked.groupby("frame"):
        pairs = cKDTree(image[["x", "y"]].values).query_pairs(SATELLITE_XY, output_type="ndarray")
        n = len(image)
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)) if len(pairs) \
            else coo_matrix((n, n))
        groups.append(connected_components(graph, directed=False)[0])
    return float(np.mean(groups))


def depth(linked, n_images):
    """Detections per image on the first plane, then in each slice of Z_BINS."""
    z = linked["z"].values
    out = {"edge": float((z < linked["z"].min() + EDGE).sum()) / n_images}
    counts, _ = np.histogram(z * 1e6, bins=Z_BINS)
    out.update({"z {}-{}".format(Z_BINS[i], Z_BINS[i + 1]): c / n_images for i, c in enumerate(counts)})
    return out


def unmatched(a, b):
    """Rows of a and of b left without a partner closer than MATCH_3D, image by image."""
    only_a, only_b = [], []
    frames_b = dict(tuple(b.groupby("frame")))
    for frame, image_a in a.groupby("frame"):
        image_b = frames_b.get(frame)
        if image_b is None:
            only_a.append(image_a)
            continue
        pa, pb = image_a[["x", "y", "z"]].values, image_b[["x", "y", "z"]].values
        # candidate pairs only (sparse), then an optimal one-to-one assignment on them
        pairs = cKDTree(pa).query_ball_tree(cKDTree(pb), MATCH_3D)
        rows = [i for i, js in enumerate(pairs) for _ in js]
        cols = [j for js in pairs for j in js]
        matched_a, matched_b = set(), set()
        if rows:
            cost = np.full((len(pa), len(pb)), 1e3)
            cost[rows, cols] = np.linalg.norm(pa[rows] - pb[cols], axis=1)
            used = sorted(set(rows)), sorted(set(cols))
            sub = cost[np.ix_(*used)]
            r, c = linear_sum_assignment(sub)
            ok = sub[r, c] < MATCH_3D
            matched_a = {used[0][i] for i in r[ok]}
            matched_b = {used[1][j] for j in c[ok]}
        only_a.append(image_a.iloc[[i for i in range(len(pa)) if i not in matched_a]])
        only_b.append(image_b.iloc[[j for j in range(len(pb)) if j not in matched_b]])
    for frame, image_b in frames_b.items():
        if frame not in set(a["frame"]):
            only_b.append(image_b)
    return pd.concat(only_a), pd.concat(only_b)


def main():
    results, name_a, name_b = sys.argv[1:4]
    table = pd.read_csv(os.path.join(results, "scan_K.csv"))
    Ks = sorted(set(table.loc[table["background"] == name_a, "K"]) & set(table.loc[table["background"] == name_b, "K"]))
    rows = []
    for K in Ks:
        a, b = load(results, name_a, K), load(results, name_b, K)
        n_images = a["frame"].nunique()
        only_a, only_b = unmatched(a, b)
        row = dict(K=K, **{"per_image_" + name_a: len(a) / n_images, "per_image_" + name_b: len(b) / n_images,
                           "matched_per_image": (len(a) - len(only_a)) / n_images,
                           "satellites_" + name_a: satellite_share(a), "satellites_" + name_b: satellite_share(b),
                           "xy_groups_per_image_" + name_a: xy_groups_per_image(a),
                           "xy_groups_per_image_" + name_b: xy_groups_per_image(b)})
        for name, linked in ((name_a, a), (name_b, b)):
            row.update({"{}: {}".format(name, k): v for k, v in depth(linked, n_images).items()})
        for name, only in ((name_a, only_a), (name_b, only_b)):
            counts = only["class"].value_counts() / n_images
            for c in CLASSES:
                row["only_{}: {}".format(name, c)] = counts.get(c, 0.0)
        rows.append(row)
        print(pd.DataFrame([row]).round(3).T.to_string(header=False), "\n", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(results, "compare_{}_{}.csv".format(name_a, name_b)), index=False)


if __name__ == "__main__":
    main()
