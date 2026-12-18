# -*- coding: utf-8 -*-

"""
Filename: analyse_trajectoires.py

Description:
Ce que donne la chaine complete Locate + Link sur les films de bacteries SIMU FILM STATISTIQUE
(N = 50, 100, 200; 100 images; distance volume-camera 30 um), au meilleur reglage de
localisation de chaque N (meilleur_par_N.csv, ecrit par synthese.py), compare a la verite
terrain.

Chaine: holotracker_cli.py, c'est-a-dire le pipeline de l'utilisateur, hologramme moyen du film
compris (et non la division par la moyenne de l'image du benchmark):
    Locate: seuil local MAD, sum_size 9, passe-haut 15, focus / passe-bas / K du meilleur
            reglage, volume de 30 a 149,5 um
    Link:   trackpy, rayon 5 um, memoire 3 images, sans longueur minimale

Ce qui est mesure:
  1. detection sur les 100 images (appariement du benchmark: glouton, 3 um en XY, 5 um en Z,
     zone a plus de 10 um des bords): precision, rappel, F1, erreurs RMS en XY et en Z;
  2. suivi: chaque detection appariee porte le numero de sa bacterie vraie.
       - purete d'une trajectoire Link: part de ses points de la bacterie majoritaire;
       - pour chaque bacterie vraie suivie au moins 20 images dans le champ:
           couverture = part de ses images couvertes par sa trajectoire Link principale,
           fragments  = nombre de trajectoires Link qui la suivent sur au moins 5 images,
           echanges   = changements de numero Link d'une image appariee a la suivante;
         separement pour les nageuses et les non-nageuses;
  3. dynamique mesuree: les trajectoires Link d'au moins 20 points, classees nageuses ou non
     par leur bacterie vraie majoritaire (pour isoler l'effet du suivi de celui d'un
     classement), nageuses lissees comme dans le film reel, passees dans
     report_bacteria_dynamics/statistiques_dynamique.py; comparees a la verite terrain.

Sorties dans report_meilleurs_reglages/trajectoires/: locate/tracks de chaque N, suivi_par_N.csv,
suivi_par_bacterie.csv, dynamique_link_vs_verite.csv; et dans report_bacteria_dynamics/
statistiques/: trajectoires_LINK_SIMU_STAT_N<N>.csv et leur dossier de statistiques.

Usage:
    python report_meilleurs_reglages/analyse_trajectoires.py
    python report_meilleurs_reglages/analyse_trajectoires.py --sans-calcul   (relit locate/tracks)
    python report_meilleurs_reglages/analyse_trajectoires.py --fond-reel     (jeu au fond reel)

Author: Simon BECKER
License: GNU General Public License v3.0
"""

import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
sys.path.insert(0, os.path.join(RACINE, "utils"))
sys.path.insert(0, os.path.join(RACINE, "report_bacteria_dynamics"))
import benchmark_detection as banc          # appariement du benchmark (3 um XY, 5 um Z)
from statistiques_dynamique import lisser_second_degre

FILMS = os.path.join(RACINE, "HOLOGRAM_DATA", "SIMULATION", "SIMU FILM STATISTIQUE")
SORTIE = os.path.join(ICI, "trajectoires")
STATS = os.path.join(RACINE, "report_bacteria_dynamics", "statistiques")
CHAMP_UM = 1024 * 0.175
MARGE_UM = 10.0              # zone comptee: a plus de 10 um des bords, comme le benchmark
Z_DEBUT_UM = 30.0            # distance volume-camera des films
LONGUEUR_MIN = 20            # images: bacteries vraies et trajectoires Link analysees
FRAGMENT_MIN = 5             # images: un fragment de suivi compte a partir de 5 points


def localiser_et_relier(n, reglage, dossier):
    """Locate puis Link par holotracker_cli.py, au reglage donne; renvoie tracks.csv."""
    film = os.path.join(FILMS, "SIMU_STAT_N{:03d}".format(n))
    commande = [sys.executable, os.path.join(RACINE, "holotracker_cli.py"),
                "--dataset", film, "--output-dir", dossier, "--z-start", str(Z_DEBUT_UM),
                "--window", "9", "--high-pass", "15", "--focus", reglage.focus,
                "--mad", "{:g}".format(reglage.K), "--low-pass", str(int(reglage.passe_bas)),
                "--search-range", "5", "--memory", "3", "--min-length", "0"]
    print(" ".join(commande), flush=True)
    subprocess.run(commande, check=True)
    shutil.rmtree(os.path.join(film, "mean"), ignore_errors=True)   # cache de l'hologramme moyen


def apparier(tracks, verite):
    """Ajoute a tracks le numero de la bacterie vraie appariee (-1: aucune) et dit, pour chaque
    point vrai, s'il est compte (zone interieure) et trouve."""
    tracks = tracks.copy()
    tracks["vraie"] = -1
    verite = verite.copy()
    verite["trouve"] = False
    for t, v in verite.groupby("HOLOGRAM NUMBER"):
        d = tracks[tracks["HOLOGRAM NUMBER"] == t]
        if d.empty:
            continue
        A = v[["X POSITION (m)", "Y POSITION (m)", "Z POSITION (m)"]].to_numpy(float)
        B = d[["X POSITION (m)", "Y POSITION (m)", "Z POSITION (m)"]].to_numpy(float)
        i, j = banc.apparie_indices(B, A)
        tracks.loc[d.index[j], "vraie"] = v["TRAJECTORY NUMBER"].to_numpy()[i]
        verite.loc[v.index[i], "trouve"] = True
    return tracks, verite


def interieur(df):
    x, y = df["X POSITION (m)"] * 1e6, df["Y POSITION (m)"] * 1e6
    return np.minimum.reduce([x, CHAMP_UM - x, y, CHAMP_UM - y]) >= MARGE_UM


def detection(tracks, verite):
    """Precision, rappel, F1 et erreurs RMS sur la zone interieure, toutes images."""
    vi = verite[interieur(verite)]
    rappel = vi.trouve.mean()
    det = tracks[interieur(tracks)]
    precision = (det.vraie >= 0).mean()
    paires = tracks[tracks.vraie >= 0].merge(
        verite, left_on=["HOLOGRAM NUMBER", "vraie"], right_on=["HOLOGRAM NUMBER", "TRAJECTORY NUMBER"],
        suffixes=("", "_v"))
    xv, yv = paires["X POSITION (m)_v"] * 1e6, paires["Y POSITION (m)_v"] * 1e6   # positions vraies
    paires = paires[np.minimum.reduce([xv, CHAMP_UM - xv, yv, CHAMP_UM - yv]) >= MARGE_UM]
    e ={c: (paires[c + " POSITION (m)"] - paires[c + " POSITION (m)_v"]) * 1e6 for c in "XYZ"}
    return dict(precision=precision, rappel=rappel, f1=2 * precision * rappel / (precision + rappel),
                erreur_xy_um=float(np.sqrt(np.mean(e["X"] ** 2 + e["Y"] ** 2))),
                erreur_z_um=float(np.sqrt(np.mean(e["Z"] ** 2))), biais_z_um=float(e["Z"].mean()))


def suivi(tracks, verite):
    """Purete des trajectoires Link; couverture, fragments et echanges des bacteries vraies.
    Les detections que Link n'a reliees a rien (TRAJECTORY NUMBER -1) ne comptent pas."""
    reliees = tracks[tracks["TRAJECTORY NUMBER"] >= 0]
    tr = reliees[reliees.vraie >= 0]
    purete = tr.groupby("TRAJECTORY NUMBER").vraie.agg(lambda s: s.value_counts().iloc[0] / len(s))
    longues = reliees.groupby("TRAJECTORY NUMBER").size()
    purete_longues = purete[purete.index.isin(longues[longues >= LONGUEUR_MIN].index)]

    nageuse = verite.groupby("TRAJECTORY NUMBER").SWIMMER.first()
    lignes = []
    for k, v in verite.groupby("TRAJECTORY NUMBER"):
        if len(v) < LONGUEUR_MIN:
            continue
        s = tr[tr.vraie == k].sort_values("HOLOGRAM NUMBER")
        comptes = s["TRAJECTORY NUMBER"].value_counts()
        principale = comptes.iloc[0] if len(comptes) else 0
        ids = s["TRAJECTORY NUMBER"].to_numpy()
        lignes.append(dict(bacterie=k, nageuse=bool(nageuse[k]), images=len(v),
                           trouvee=float(len(s) / len(v)), couverture=float(principale / len(v)),
                           fragments=int((comptes >= FRAGMENT_MIN).sum()),
                           echanges=int((ids[1:] != ids[:-1]).sum())))
    return purete_longues, pd.DataFrame(lignes)


def trajectoires_pour_statistiques(tracks, verite, nom):
    """Trajectoires Link d'au moins LONGUEUR_MIN points, au format de extraire_trajectoires.py
    (um, Z sans la distance volume-camera), nageuses lissees comme les reelles."""
    nageuse = verite.groupby("TRAJECTORY NUMBER").SWIMMER.first()
    tr = tracks[tracks["TRAJECTORY NUMBER"] >= 0]
    longues = tr.groupby("TRAJECTORY NUMBER").size()
    tr = tr[tr["TRAJECTORY NUMBER"].isin(longues[longues >= LONGUEUR_MIN].index)]
    majoritaire = tr[tr.vraie >= 0].groupby("TRAJECTORY NUMBER").vraie.agg(lambda s: s.mode().iloc[0])
    tr = tr[tr["TRAJECTORY NUMBER"].isin(majoritaire.index)]
    t = pd.DataFrame({"traj": tr["TRAJECTORY NUMBER"], "t": tr["HOLOGRAM NUMBER"],
                      "x": tr["X POSITION (m)"] * 1e6, "y": tr["Y POSITION (m)"] * 1e6,
                      "z": tr["Z POSITION (m)"] * 1e6 - Z_DEBUT_UM,
                      "nageuse": nageuse[majoritaire[tr["TRAJECTORY NUMBER"]].to_numpy()].to_numpy(),
                      "source": nom}).sort_values(["traj", "t"]).reset_index(drop=True)
    # trous de Link (memoire): comblés par interpolation, comme le replay
    morceaux = []
    for k, d in t.groupby("traj"):
        d = d.drop_duplicates("t").set_index("t")
        d = d.reindex(np.arange(d.index.min(), d.index.max() + 1))
        nage = bool(d.nageuse.dropna().iloc[0])
        d[["x", "y", "z"]] = d[["x", "y", "z"]].interpolate()
        d["traj"], d["nageuse"], d["source"] = k, nage, nom
        if nage:
            for c in ("x", "y", "z"):
                d[c] = lisser_second_degre(d[c].to_numpy(), 3)
        morceaux.append(d.reset_index())
    t = pd.concat(morceaux, ignore_index=True).dropna(subset=["x", "y", "z"])
    t["traj"] = t.traj.astype(int)
    t["nageuse"] = t.nageuse.astype(bool)
    return t


def resume_dynamique(source):
    """Quelques grandeurs de modele_statistique.json."""
    m = json.load(open(os.path.join(STATS, source, "modele_statistique.json"), encoding="utf-8"))
    n, nn = m["nageuses"], m["non_nageuses"]
    return dict(
        trajectoires=m["population"]["trajectoires"], nageuses=m["population"]["nageuses"],
        vitesse_mediane=n["vitesse_par_trajectoire_um_par_image"]["p50"],
        cv_vitesse=n["cv_vitesse_le_long_d_une_trajectoire"]["p50"],
        D_r=n["D_r_rad2_par_image"], angle_par_image_p50=n["angle_tourne_par_image_deg"]["p50"],
        virages=n["virages"]["nombre"], intervalle_virages=n["virages"]["intervalle_moyen_images"],
        rectitude_25=n["rectitude"]["25 images"]["p50"],
        D_xy_non_nageuses=nn["D_xy_um2_par_image"]["p50"], D_z_non_nageuses=nn["D_z_um2_par_image"]["p50"],
        sigma_z_non_nageuses=nn["sigma_z_um"]["p50"], kurtosis_pas_z=nn["queue_des_pas"]["kurtosis_pas_z"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("--sans-calcul", action="store_true", help="relit les tracks.csv deja calcules")
    parser.add_argument("--fond-reel", action="store_true",
                        help="films SIMU FILM STATISTIQUE FOND REEL (meme verite terrain, fond reel, bruit 0,011, "
                             "pupille NA 0,9), sorties dans trajectoires_fond_reel/")
    a = parser.parse_args()
    global FILMS, SORTIE
    prefixe = "LINK_"
    if a.fond_reel:
        FILMS = FILMS + " FOND REEL"
        SORTIE = SORTIE + "_fond_reel"
        prefixe = "LINK_FOND_REEL_"
    meilleur = pd.read_csv(os.path.join(ICI, "meilleur_par_N.csv"))
    meilleur = meilleur[meilleur.jeu == "bacteries"]

    lignes_suivi, lignes_bact, lignes_dyn = [], [], []
    for _, r in meilleur.sort_values("densite").iterrows():
        n = int(r.densite)
        dossier = os.path.join(SORTIE, "N{:03d}".format(n))
        if not a.sans_calcul:
            localiser_et_relier(n, r, dossier)
        tracks = pd.read_csv(os.path.join(dossier, "tracks.csv"))
        verite = pd.read_csv(os.path.join(FILMS, "SIMU_STAT_N{:03d}".format(n), "verite_terrain.csv"))
        tracks, verite = apparier(tracks, verite)

        det = detection(tracks, verite)
        purete, par_bact = suivi(tracks, verite)
        par_bact.insert(0, "N", n)
        lignes_bact.append(par_bact)
        ligne = dict(N=n, focus=r.focus, passe_bas=r.passe_bas, K=r.K, **det,
                     trajectoires_link=int(tracks.loc[tracks["TRAJECTORY NUMBER"] >= 0,
                                                      "TRAJECTORY NUMBER"].nunique()),
                     trajectoires_link_20=int(len(purete)),
                     purete_mediane=float(purete.median()), part_pures_95=float((purete >= 0.95).mean()))
        for nom, g in (("nageuses", par_bact[par_bact.nageuse]), ("non_nageuses", par_bact[~par_bact.nageuse])):
            ligne.update({"{}_bacteries".format(nom): len(g),
                          "{}_couverture".format(nom): float(g.couverture.median()),
                          "{}_suivies_80".format(nom): float((g.couverture >= 0.8).mean()),
                          "{}_fragments_moyen".format(nom): float(g.fragments.mean()),
                          "{}_echanges_moyen".format(nom): float(g.echanges.mean())})
        lignes_suivi.append(ligne)

        # dynamique: Link contre verite terrain
        source = prefixe + "SIMU_STAT_N{:03d}".format(n)
        t = trajectoires_pour_statistiques(tracks, verite, source)
        t.to_csv(os.path.join(STATS, "trajectoires_{}.csv".format(source)), index=False)
        subprocess.run([sys.executable, os.path.join(RACINE, "report_bacteria_dynamics",
                                                     "statistiques_dynamique.py"), source], check=True)
        for nom in ("SIMU_STAT_N{:03d}".format(n), source):
            lignes_dyn.append(dict(N=n, source="Link" if nom == source else "verite", **resume_dynamique(nom)))

    os.makedirs(SORTIE, exist_ok=True)
    suivi_df = pd.DataFrame(lignes_suivi)
    suivi_df.to_csv(os.path.join(SORTIE, "suivi_par_N.csv"), index=False)
    pd.concat(lignes_bact).to_csv(os.path.join(SORTIE, "suivi_par_bacterie.csv"), index=False)
    dyn = pd.DataFrame(lignes_dyn)
    dyn.to_csv(os.path.join(SORTIE, "dynamique_link_vs_verite.csv"), index=False)
    pd.set_option("display.width", 250)
    print(suivi_df.round(3).T.to_string())
    print(dyn.round(4).T.to_string())


if __name__ == "__main__":
    main()
