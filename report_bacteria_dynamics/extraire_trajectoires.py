# -*- coding: utf-8 -*-

"""
Filename: extraire_trajectoires.py

Description:
Les trajectoires dont on tire les statistiques de nage, dans un format commun:
    traj, t (image), x, y, z (um), nageuse (bool), source

Deux sources reelles, de meme qualite:
  - replay: les trois films SIMU REPLAY FILM REEL (HOLOGRAM_DATA/SIMULATION), leur verite
    terrain. Ce sont des fenetres de 100 images de Film REF 2, filtrees (fantomes retires,
    trajectoires d'au moins 100 images sur le film reel), trous de Link combles.
  - film_REF_2: les 3000 images de Film REF 2, filtrees EXACTEMENT comme le replay, par les
    fonctions du generateur (Simu-Bacteria-Holograms/SIMU_FILM_REF/generate_film_ref_replay.py:
    load_tracks, fantomes, filtrer). Dix fois plus de nageuses que les trois fenetres.

Dans les deux cas, comme dans le replay:
  - nageuses: positions lissees (regression locale du second degre sur +/- 3 images,
    dynamique_bacteries.py): la vitesse est propre, mais l'ondulation rapide est effacee;
  - non-nageuses: positions brutes de Link (bruit de localisation compris).
Pour mesurer l'ondulation, film_REF_2 garde aussi les positions BRUTES des nageuses
(colonnes xb, yb, zb).

Et, pour valider le generateur statistique (Simu-Bacteria-Holograms/SIMU_FILM_REF/
generate_film_statistique.py), la source "statistique": la verite terrain de chacun de ses films
(SIMU FILM STATISTIQUE/SIMU_STAT_N<N>/), nageuses lissees comme les reelles (second degre sur
+/- 3 images), pour que les statistiques se comparent a armes egales.

Sorties dans report_bacteria_dynamics/statistiques/: trajectoires_replay.csv,
trajectoires_film_REF_2.csv; trajectoires_SIMU_STAT_N<N>.csv pour la source statistique.

Usage:
    python report_bacteria_dynamics/extraire_trajectoires.py
    python report_bacteria_dynamics/extraire_trajectoires.py statistique [dossier des films]

Author: Simon BECKER
License: GNU General Public License v3.0
"""

import json
import os
import sys

import numpy as np
import pandas as pd

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
SORTIE = os.path.join(ICI, "statistiques")
REPLAY = os.path.join(RACINE, "HOLOGRAM_DATA", "SIMULATION", "SIMU REPLAY FILM REEL")
STATISTIQUE = os.path.join(RACINE, "HOLOGRAM_DATA", "SIMULATION", "SIMU FILM STATISTIQUE")
RESULTATS_REF_2 = os.path.join(ICI, "resultats_film_REF_2")
GENERATEUR = "C:/TRAVAIL/RepositoriesGithub/Simu-Bacteria-Holograms/SIMU_FILM_REF"


def trajectoires_replay():
    """Verite terrain des trois films replay, en um; un numero de trajectoire unique par film."""
    morceaux = []
    for i in (1, 2, 3):
        v = pd.read_csv(os.path.join(REPLAY, "SIMU_REPLAY_BACTERIA_2_{}".format(i),
                                     "verite_terrain.csv"))
        morceaux.append(pd.DataFrame({
            "traj": 1000 * i + v["TRAJECTORY NUMBER"], "t": v["HOLOGRAM NUMBER"],
            "x": v["X POSITION (m)"] * 1e6, "y": v["Y POSITION (m)"] * 1e6,
            "z": v["Z POSITION (m)"] * 1e6, "nageuse": v["SWIMMER"].astype(bool),
            "source": "replay_{}".format(i)}))
    return pd.concat(morceaux, ignore_index=True)


def trajectoires_film_REF_2():
    """Les 3000 images de Film REF 2, filtrees comme le replay (fonctions du generateur)."""
    sys.path.insert(0, GENERATEUR)
    import generate_film_ref_replay as replay

    n_images = 3000
    tracks, par = replay.load_tracks(RESULTATS_REF_2, 1, n_images, immobiles="bruts")
    fant = replay.fantomes(RESULTATS_REF_2)
    brutes = replay.positions_brutes(RESULTATS_REF_2)
    duree = (brutes.groupby("traj").t.max() - brutes.groupby("traj").t.min() + 1).to_dict()
    gardees, bilan = replay.filtrer(tracks, 1, n_images, set(fant.fantome), duree)
    print("Film REF 2:", {k: v for k, v in bilan.items() if k != "criteres"})

    brutes = brutes.set_index(["traj", "t"]).sort_index()
    morceaux = []
    for k in gardees:
        d = tracks[k]
        m = pd.DataFrame({"traj": k, "t": d.index.to_numpy(), "x": d.x.to_numpy(),
                          "y": d.y.to_numpy(), "z": d.z.to_numpy(),
                          "nageuse": bool(par.loc[k, "nageuse"]), "source": "film_REF_2"})
        # positions brutes de Link (NaN dans les trous), pour l'ondulation des nageuses
        b = brutes.loc[k].reindex(m.t)
        m["xb"], m["yb"], m["zb"] = b.x.to_numpy(), b.y.to_numpy(), b.z.to_numpy()
        morceaux.append(m)
    return pd.concat(morceaux, ignore_index=True)


def trajectoires_statistique(dossier):
    """Verite terrain d'un film du generateur statistique; nageuses lissees comme les reelles."""
    from statistiques_dynamique import lisser_second_degre
    v = pd.read_csv(os.path.join(dossier, "verite_terrain.csv"))
    # Z de la verite terrain = distance au capteur; on retire la distance volume-camera pour
    # retrouver la geometrie du film reel (parois a 3 et 107 um)
    with open(os.path.join(dossier, "parametres.json"), encoding="utf-8") as fp:
        decalage = json.load(fp).get("distance_volume_camera_um", 0.0)
    t = pd.DataFrame({
        "traj": v["TRAJECTORY NUMBER"], "t": v["HOLOGRAM NUMBER"],
        "x": v["X POSITION (m)"] * 1e6, "y": v["Y POSITION (m)"] * 1e6,
        "z": v["Z POSITION (m)"] * 1e6 - decalage, "nageuse": v["SWIMMER"].astype(bool),
        "source": os.path.basename(dossier)}).sort_values(["traj", "t"]).reset_index(drop=True)
    for k, d in t[t.nageuse].groupby("traj"):
        if len(d) < 3:
            continue
        for c in ("x", "y", "z"):
            t.loc[d.index, c] = lisser_second_degre(d[c].to_numpy(), 3)
    return t.dropna(subset=["x", "y", "z"])


def ecrire(nom, t):
    t.to_csv(os.path.join(SORTIE, "trajectoires_{}.csv".format(nom)), index=False)
    par = t.groupby("traj").nageuse.first()
    print("{}: {} trajectoires dont {} nageuses, {} points dont {} de nageuses".format(
        nom, len(par), int(par.sum()), len(t), int(t.nageuse.sum())))


def main():
    os.makedirs(SORTIE, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "statistique":
        racine = sys.argv[2] if len(sys.argv) > 2 else STATISTIQUE
        for nom in sorted(os.listdir(racine)):
            if nom.startswith("SIMU_STAT_N"):
                ecrire(nom, trajectoires_statistique(os.path.join(racine, nom)))
    else:
        ecrire("replay", trajectoires_replay())
        ecrire("film_REF_2", trajectoires_film_REF_2())


if __name__ == "__main__":
    main()
