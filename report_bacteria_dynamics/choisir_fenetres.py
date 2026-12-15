"""
Choix de fenetres de 100 images d'un long film reel, ou les detections sont bonnes et les
trajectoires interessantes, pour les rejouer en simulation
(Simu-Bacteria-Holograms/SIMU_FILM_REF/generate_film_ref_replay.py).

Entree: le dossier de resultats de dynamique_bacteries.py (localisations, TRAJECTORIES_link.csv,
trajectoires_lissees.csv, par_trajectoire.csv, trajectoires_fantomes.csv).

Changements brusques de direction (run and tumble, demi-tours): nageuse, vitesse lissee > 0,4
um/image 4 images avant et 4 images apres, angle entre ces deux vitesses > 90 deg; evenements
separes d'au moins 8 images sur une meme trajectoire. "Isole": aucune autre detection a moins de
8 um a cet instant (sinon ce peut etre un echange d'identite par Link au croisement de deux
bacteries, ou le fantome axial a 5,5 um).

Note de chaque fenetre (debut tous les 10 images), somme de variables centrees reduites:
  + part des detections liees en trajectoires    (detections bonnes)
  - part des detections dans des fantomes
  - coefficient de variation du nombre de detections par image
  + nageuses presentes au moins 60 images dans la fenetre   (belles trajectoires)
  + changements de direction isoles
On garde les N meilleures fenetres sans recouvrement.

Sorties dans le dossier de resultats: fenetres.csv (toutes les fenetres et leur note),
evenements_direction.csv, fenetres_choisies.json.

  python report_bacteria_dynamics/choisir_fenetres.py report_bacteria_dynamics/resultats_film_REF_2
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

LONGUEUR = 100
PAS = 10
K = 4                    # images de part et d'autre de l'evenement
V_MIN = 0.4              # um/image
ISOLE_UM = 8.0
LONGUE = 60              # images dans la fenetre


def evenements(L, nageuses, loc):
    P = {t: g[["X POSITION (m)", "Y POSITION (m)", "Z POSITION (m)"]].to_numpy() * 1e6
         for t, g in loc.groupby("HOLOGRAM NUMBER")}
    ev = []
    for k, g in L[L.traj.isin(nageuses)].groupby("traj"):
        g = g.set_index("t")
        V = g[["vx", "vy", "vz"]]
        s = np.sqrt((V ** 2).sum(axis=1))
        dernier = -10 ** 9
        for t in g.index:
            if t - K in g.index and t + K in g.index and s[t - K] > V_MIN and s[t + K] > V_MIN:
                a, b = V.loc[t - K].to_numpy(), V.loc[t + K].to_numpy()
                c = np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b)
                if c < 0 and t - dernier > 2 * K:
                    p = g.loc[t, ["x", "y", "z"]].to_numpy(float)
                    d = np.sort(np.linalg.norm(P[t] - p, axis=1))
                    autre = d[1] if d[0] < 1.0 else d[0]
                    ev.append((k, t, np.degrees(np.arccos(c)), s[t - K:t + K].min(), autre))
                    dernier = t
    return pd.DataFrame(ev, columns=["traj", "t", "angle_deg", "vitesse_min_um_par_image",
                                     "autre_detection_la_plus_proche_um"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("resultats")
    ap.add_argument("--nombre", type=int, default=3)
    args = ap.parse_args()
    r = args.resultats
    par = pd.read_csv(os.path.join(r, "par_trajectoire.csv"))
    L = pd.read_csv(os.path.join(r, "trajectoires_lissees.csv")).dropna()
    loc = pd.read_csv(os.path.join(r, "localisations_local_MAD_CCL.csv"))
    lk = pd.read_csv(os.path.join(r, "TRAJECTORIES_link.csv"))
    gh = pd.read_csv(os.path.join(r, "trajectoires_fantomes.csv"))
    nag = set(par.traj[par.nageuse])

    det = loc.groupby("HOLOGRAM NUMBER").size()
    lie = L.groupby("t").size().reindex(det.index, fill_value=0)
    fant = lk[lk["TRAJECTORY NUMBER"].isin(gh.fantome)].groupby("HOLOGRAM NUMBER").size() \
        .reindex(det.index, fill_value=0)
    ev = evenements(L, nag, loc)
    ev.to_csv(os.path.join(r, "evenements_direction.csv"), index=False)
    evi = ev[ev.autre_detection_la_plus_proche_um > ISOLE_UM]

    lignes = []
    t_min, t_max = int(det.index.min()), int(det.index.max())
    for s0 in range(t_min, t_max - LONGUEUR + 2, PAS):
        s1 = s0 + LONGUEUR - 1
        n_in = L[(L.t >= s0) & (L.t <= s1)].groupby("traj").size()
        d = det.loc[s0:s1]
        lignes.append(dict(debut=s0, fin=s1, detections_par_image=d.mean(), cv_detections=d.std() / d.mean(),
                           lies_par_image=lie.loc[s0:s1].mean(), part_liee=lie.loc[s0:s1].sum() / d.sum(),
                           part_fantomes=fant.loc[s0:s1].sum() / d.sum(),
                           nageuses_longues=int(sum(1 for k, n in n_in.items() if n >= LONGUE and k in nag)),
                           trajectoires_longues=int((n_in >= LONGUE).sum()),
                           changements_direction=int(((ev.t >= s0) & (ev.t <= s1)).sum()),
                           changements_direction_isoles=int(((evi.t >= s0) & (evi.t <= s1)).sum())))
    W = pd.DataFrame(lignes)
    z = lambda c: (W[c] - W[c].mean()) / W[c].std()
    W["note"] = (z("part_liee") - z("part_fantomes") - z("cv_detections") + z("nageuses_longues")
                 + z("changements_direction_isoles"))
    W.to_csv(os.path.join(r, "fenetres.csv"), index=False)

    choix = []
    for _, w in W.sort_values("note", ascending=False).iterrows():
        if all(abs(w.debut - c) >= LONGUEUR for c in choix):
            choix.append(int(w.debut))
        if len(choix) == args.nombre:
            break
    choix.sort()
    sortie = dict(longueur=LONGUEUR, debuts=choix,
                  fenetres=W[W.debut.isin(choix)].round(4).to_dict(orient="records"),
                  mediane_du_film=W.drop(columns=["debut", "fin"]).median().round(4).to_dict(),
                  evenements_isoles=[e for e in evi.round(3).to_dict(orient="records")
                                     if any(c <= e["t"] < c + LONGUEUR for c in choix)])
    with open(os.path.join(r, "fenetres_choisies.json"), "w", encoding="utf-8") as fp:
        json.dump(sortie, fp, indent=1)
    print(W[W.debut.isin(choix)].round(3).to_string(index=False))
    print("mediane du film:", sortie["mediane_du_film"])
    print("evenements:", len(ev), "dont isoles:", len(evi))


if __name__ == "__main__":
    main()
