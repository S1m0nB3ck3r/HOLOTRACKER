# -*- coding: utf-8 -*-

"""
Filename: synthese.py

Description:
Synthese du balayage de lancer.sh: pour chaque jeu (bacteries des films SIMU FILM STATISTIQUE,
billes SPHERE_PSP) et chaque N, le meilleur reglage de localisation (critere de focus, filtre
passe-bas, K du seuil local MAD), choisi sur le F1, avec sa precision, son rappel et ses erreurs
de position.

Entree: les balayage_K.csv des sous-repertoires resultats_* (un par jeu, passe-bas et focus),
ecrits par report_benchmark/benchmark.py. Scores sur la zone a plus de 10 um des bords,
appariement glouton 3 um en XY, 5 um en Z (voir l'en-tete de benchmark.py).

Erreurs de position, sur les paires appariees de la densite:
    erreur XY = racine de la moyenne de (ex^2 + ey^2)     (RMS dans le plan)
    erreur Z  = racine de la moyenne de ez^2               (RMS axiale)
    biais Z   = moyenne de ez

Sorties dans report_meilleurs_reglages/:
    tous_reglages.csv      une ligne par (jeu, N, focus, passe-bas, K)
    meilleur_par_N.csv     le meilleur reglage de chaque (jeu, N)
    meilleur_par_focus.csv le meilleur (passe-bas, K) de chaque (jeu, N, focus)
    reglage_unique.csv     le meilleur reglage unique de chaque jeu (F1 moyen sur les N maximal)
    f1_vs_N.png, erreurs_vs_N.png

Usage:
    python report_meilleurs_reglages/synthese.py

Author: Simon BECKER
License: GNU General Public License v3.0
"""

import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(ICI), "utils"))
import style_figures as sf                  # traits et marqueurs lisibles en noir et blanc

FOCUS = ("SUM_OF_VARIANCE", "TENEGRAD", "SUM_OF_GRADIENT", "SUM_OF_LAPLACIAN", "SUM_OF_INTENSITY")
JEUX = {"SIMU FILM STATISTIQUE": "bacteries", "SPHERE_PSP": "billes"}
NOMS_PASSE_BAS = {0: "aucun", 244: "244 px (NA 0,9)", 150: "150 px (NA 0,55)"}

# nom d'un sous-repertoire: resultats_ss9_hp15_m64x25[_FOCUS][_pb244][_z30]_h10_local-MAD_JEU
MOTIF = re.compile(r"resultats_ss(\d+)_hp15_m64x25(?:_([A-Z_]+?))?(?:_pb(\d+))?(?:_z\d+)?_h10"
                   r"_local-MAD_(.+)$")


def lire_balayages():
    """Toutes les lignes (hologramme, K) de tous les sous-repertoires, avec jeu, focus, passe-bas."""
    morceaux = []
    for dossier in sorted(glob.glob(os.path.join(ICI, "resultats_*"))):
        m = MOTIF.match(os.path.basename(dossier))
        chemin = os.path.join(dossier, "balayage_K.csv")
        if not m or m.group(4) not in JEUX or not os.path.exists(chemin):
            continue
        b = pd.read_csv(chemin, dtype={"trouves": str})
        b["jeu"] = JEUX[m.group(4)]
        b["sum_size"] = int(m.group(1))
        b["focus"] = m.group(2) or "SUM_OF_VARIANCE"   # le focus par defaut n'est pas nomme
        b["passe_bas"] = int(m.group(3) or 0)
        morceaux.append(b)
    return pd.concat(morceaux, ignore_index=True)


def scores(b):
    """Scores d'un groupe d'hologrammes (une densite) a un reglage donne."""
    n = b.appariees.sum()
    e2xy = (b.somme_e2x.sum() + b.somme_e2y.sum()) / n if n else np.nan
    return pd.Series(dict(
        f1=b.f1.mean(), precision=b.precision.mean(), rappel=b.rappel.mean(),
        erreur_xy_um=np.sqrt(e2xy) * 1e6, erreur_z_um=np.sqrt(b.somme_e2z.sum() / n) * 1e6 if n else np.nan,
        biais_z_um=b.somme_ez.sum() / n * 1e6 if n else np.nan, appariees=int(n),
        hologrammes=len(b)))


def main():
    b = lire_balayages()
    cles = ["jeu", "densite", "focus", "passe_bas", "K"]
    tous = b.groupby(cles).apply(scores).reset_index()
    tous.to_csv(os.path.join(ICI, "tous_reglages.csv"), index=False)

    meilleur = tous.loc[tous.groupby(["jeu", "densite"]).f1.idxmax()]
    meilleur.to_csv(os.path.join(ICI, "meilleur_par_N.csv"), index=False)
    par_focus = tous.loc[tous.groupby(["jeu", "densite", "focus"]).f1.idxmax()]
    par_focus.to_csv(os.path.join(ICI, "meilleur_par_focus.csv"), index=False)

    # reglage unique d'un jeu: (focus, passe-bas, K) au F1 moyen sur les N maximal
    f1_moyen = tous.groupby(["jeu", "focus", "passe_bas", "K"]).f1.mean().reset_index()
    uniques = []
    for jeu, f in f1_moyen.groupby("jeu"):
        r = f.loc[f.f1.idxmax()]
        sel = tous[(tous.jeu == jeu) & (tous.focus == r.focus) & (tous.passe_bas == r.passe_bas)
                   & (tous.K == r.K)]
        uniques.append(sel)
    unique = pd.concat(uniques)
    unique.to_csv(os.path.join(ICI, "reglage_unique.csv"), index=False)

    pd.set_option("display.width", 200)
    colonnes = ["densite", "focus", "passe_bas", "K", "f1", "precision", "rappel",
                "erreur_xy_um", "erreur_z_um", "biais_z_um"]
    for jeu in ("bacteries", "billes"):
        print("\n=== {} : meilleur reglage par N ===".format(jeu))
        print(meilleur[meilleur.jeu == jeu][colonnes].round(3).to_string(index=False))
        print("--- {} : reglage unique ---".format(jeu))
        print(unique[unique.jeu == jeu][colonnes].round(3).to_string(index=False))
        print("--- {} : F1 au meilleur (passe-bas, K) de chaque focus ---".format(jeu))
        p = par_focus[par_focus.jeu == jeu].pivot(index="densite", columns="focus", values="f1")
        print(p.round(3).to_string())
        print("--- {} : F1 au meilleur (focus, K) de chaque passe-bas ---".format(jeu))
        q = tous[tous.jeu == jeu].groupby(["densite", "passe_bas"]).f1.max().unstack()
        print(q.round(3).to_string())

    graphes(tous)


def graphes(tous):
    """F1 et erreurs selon N, au meilleur (passe-bas, K) de chaque focus; un panneau par jeu."""
    for nom, colonnes, titre in (("f1_vs_N.png", ["f1"], "F1"),
                                 ("erreurs_vs_N.png", ["erreur_xy_um", "erreur_z_um"],
                                  "RMS error (um)")):
        fig, axes = plt.subplots(len(colonnes), 2, figsize=(11, 4.2 * len(colonnes)), squeeze=False)
        for j, jeu in enumerate(("bacteries", "billes")):
            t = tous[tous.jeu == jeu]
            for i, col in enumerate(colonnes):
                ax = axes[i, j]
                for focus in FOCUS:
                    f = t[t.focus == focus]
                    if f.empty:
                        continue
                    m = f.loc[f.groupby("densite").f1.idxmax()].sort_values("densite")
                    ax.plot(m.densite, m[col], label=sf.NOMS_FOCUS[focus], **sf.STYLE_FOCUS[focus])
                ax.set_xscale("log")
                ax.set_xlabel("N (objects per hologram)")
                ax.set_ylabel(titre if len(colonnes) == 1 else
                              {"erreur_xy_um": "XY RMS error (um)", "erreur_z_um": "Z RMS error (um)"}[col])
                ax.set_title("{} (best low-pass and K per criterion)".format(
                    "bacteria films" if jeu == "bacteries" else "PS beads"))
                ax.grid(alpha=0.3)
        axes[-1, 0].legend(loc="upper center", bbox_to_anchor=(1.1, -0.18), ncol=5, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(ICI, nom), dpi=130, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
