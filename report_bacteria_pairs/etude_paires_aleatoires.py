# -*- coding: utf-8 -*-

"""
Filename: etude_paires_aleatoires.py

Description:
Separation de deux bacteries quelconques: a partir de quelle distance HOLOTRACKER Locate
voit-il deux bacteries prises au hasard comme deux objets ?

Jeu HOLOGRAM_DATA/SIMULATION/BACTERIA_PAIRS_ALEATOIRES (Simu-Bacteria-Holograms,
SIMU_BACT_PAIRS/generate_random_bact_pairs.py): une paire par hologramme, au centre de l'image
a Z = 50 um du capteur, 30 hologrammes par distance (2 a 20 um). Pour chaque hologramme,
l'axe de la paire et l'orientation des deux batonnets sont tires au hasard (isotropes).
On mesure donc un taux de separation selon la seule distance, moyenne sur les orientations,
comme dans un vrai echantillon. La dependance a l'angle de la paire est mesuree a part, sur
les billes (SPHERE_PAIRS_D08).

Mesure et classement: ceux de etude_separation_paires.py, reutilises tels quels (memes
reglages que l'article: local MAD K = 25, SUM_OF_VARIANCE, sum_size 9, passe-haut 15, CCL3D
en connexite 26). Une paire est resolue si la boite de +-15 um autour d'elle contient
exactement deux detections, chacune du cote de sa bacterie et a moins de 3 um (XY) / 5 um (Z).

Variantes (--focus, --passe-bas): un autre critere de focus, ou un filtre passe-bas en plus
du passe-haut. Sorties dans resultats_aleatoires_K<K>[_<focus>][_pb<rayon>]/.

Sorties, dans report_bacteria_pairs/resultats_aleatoires_K<K>/:
    index_traite.csv, detections.csv     la mesure (GPU)
    mesures.csv                          une ligne par hologramme: categorie, erreurs
    taux_par_distance.csv                une ligne par distance: taux, intervalle de Wilson
    taux_par_elevation.csv               idem, par distance et classe d'elevation de l'axe
    d50_d90.csv                          d50 et d90, toutes paires
    taux_resolution_aleatoires.png       taux selon d, et repartition des detections

Usage:
    python report_bacteria_pairs/etude_paires_aleatoires.py
    python report_bacteria_pairs/etude_paires_aleatoires.py --sans-mesure   (sans GPU)
    python report_bacteria_pairs/etude_paires_aleatoires.py --passe-bas 150
    python report_bacteria_pairs/etude_paires_aleatoires.py --focus TENEGRAD --K 14.99
        (K unique de TENEGRAD au banc de densite, report_choix_focus_seuil)

Author: Simon BECKER
mail: simon.becker@univ-lorraine.fr

License: GNU General Public License v3.0
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

import etude_separation_paires as etude     # mesure, classement, Wilson, d50 (fixe aussi
import style_figures as sf                  # CUPY_ACCELERATORS et le chemin de utils/)

import matplotlib.pyplot as plt

JEU = "BACTERIA_PAIRS_ALEATOIRES"
# classes d'elevation de l'axe de la paire (0 = laterale, 90 = axiale); avec un axe isotrope,
# elles regroupent 50 %, 37 % et 13 % des paires
ELEVATIONS = [0, 30, 60, 90.001]
NOMS_ELEVATIONS = ["axis < 30° from the xy plane", "30° to 60°", "> 60° (near axial)"]


def taux_par_groupe(paires, colonnes):
    """Une ligne par groupe: nombre de paires, resolues, taux, intervalle de Wilson, et la
    part de chaque categorie (0, 1 fusion, 2 resolue, 2 mal placees, >2)."""
    lignes = []
    for cle, g in paires.groupby(colonnes, observed=True):
        cle = cle if isinstance(cle, tuple) else (cle,)
        n, r = len(g), int((g.categorie == "2 resolue").sum())
        bas, haut = etude.intervalle_wilson(r, n)
        ligne = dict(zip(colonnes, cle), n=n, resolues=r, taux=r / n, ic_bas=bas, ic_haut=haut)
        for c in etude.CATEGORIES:
            ligne["part " + c] = (g.categorie == c).mean()
        lignes.append(ligne)
    return pd.DataFrame(lignes)


def graphe(taux, taux_elev, d5090, sortie, titre):
    """A gauche le taux selon d (toutes paires, puis par elevation), a droite la repartition
    des detections dans la boite. Traits et marqueurs distincts: lisible en noir et blanc."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ax.errorbar(taux.d_um, taux.taux, yerr=[taux.taux - taux.ic_bas, taux.ic_haut - taux.taux],
                color="#000000", linestyle="-", marker="o", markersize=5, linewidth=1.8,
                elinewidth=0.8, capsize=2, label="all pairs (30 per distance)")
    for i, nom in enumerate(NOMS_ELEVATIONS):
        g = taux_elev[taux_elev.elevation == nom].sort_values("d_um")
        ax.plot(g.d_um, g.taux, color=sf.COULEURS[i + 1], linestyle=sf.TRAITS[i + 1],
                marker=sf.MARQUEURS[i + 1], markersize=4, linewidth=1.1,
                label="{} ({} pairs)".format(nom, int(g.n.sum())))
    for niveau, trait in (("d50", "--"), ("d90", ":")):
        l = d5090.iloc[0]
        if l[niveau + "_borne"] == "":
            ax.axvline(l[niveau + "_um"], color="#7f7f7f", linestyle=trait, linewidth=0.9)
            ax.text(l[niveau + "_um"], 0.03 if niveau == "d50" else 0.12,
                    " $d_{{{}}}$ = {:.1f} µm".format(niveau[1:], l[niveau + "_um"]),
                    fontsize=8, color="#555555")
    ax.set_xscale("log")
    ax.set_xticks(taux.d_um)
    ax.set_xticklabels(["{:g}".format(d) for d in taux.d_um])
    ax.set_xlabel("center-to-center distance d (µm)")
    ax.set_ylabel("fraction of pairs resolved")
    ax.set_ylim(-0.03, 1.05)
    # legende sous le graphe: dans les axes, elle couvre toujours une partie des points
    ax.legend(fontsize=7.5, frameon=False, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.16))

    # repartition: une barre par distance, une hachure par categorie (noir et blanc)
    x = np.arange(len(taux))
    bas = np.zeros(len(taux))
    hachures = ("", "///", "", "xxx", "...")
    gris = ("#ffffff", "#bdbdbd", "#000000", "#7f7f7f", "#e0e0e0")
    noms = ("0", "1 (merged)", "2 resolved", "2 misplaced", "> 2")    # titres en anglais
    for c, nom, h, coul in zip(etude.CATEGORIES, noms, hachures, gris):
        ax2.bar(x, taux["part " + c], bottom=bas, width=0.85, color=coul, hatch=h,
                edgecolor="#333333", linewidth=0.5, label=nom)
        bas += taux["part " + c].to_numpy()
    ax2.set_xticks(x)
    ax2.set_xticklabels(["{:g}".format(d) for d in taux.d_um])
    ax2.set_xlabel("center-to-center distance d (µm)")
    ax2.set_ylabel("fraction of pairs")
    ax2.grid(False)
    ax2.legend(title="detections in the box", fontsize=7.5, title_fontsize=7.5,
               frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("Random bacterium pairs (axis and orientations isotropic) - " + titre,
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(sortie, "taux_resolution_aleatoires.png"), dpi=150,
                bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("--K", type=float, default=etude.K_DEFAUT,
                        help="facteur du seuil local MAD (defaut 25, celui de l'article)")
    parser.add_argument("--focus", default=etude.FOCUS_DEFAUT, choices=etude.FOCUS_COMPARES,
                        help="critere de focus (defaut SUM_OF_VARIANCE, celui du GUI)")
    parser.add_argument("--passe-bas", type=int, default=etude.PASSE_BAS,
                        help="rayon du filtre passe-bas en pixels du spectre (defaut 0: aucun)")
    parser.add_argument("--sans-mesure", action="store_true",
                        help="refait l'analyse et le graphe depuis les CSV, sans GPU")
    a = parser.parse_args()

    sortie = os.path.join(etude.ICI, "resultats_aleatoires_K{:g}".format(a.K)
                          + ("_" + a.focus if a.focus != etude.FOCUS_DEFAUT else "")
                          + ("_pb{}".format(a.passe_bas) if a.passe_bas else ""))
    os.makedirs(sortie, exist_ok=True)
    titre = "local MAD K = {:g}, {} s = {}, high-pass {}".format(
        a.K, sf.NOMS_FOCUS[a.focus], etude.SUM_SIZE, etude.PASSE_HAUT)
    if a.passe_bas:
        titre += ", low-pass {}".format(a.passe_bas)

    # 1. mesure (GPU) ou relecture
    fichier_index = os.path.join(sortie, "index_traite.csv")
    fichier_detections = os.path.join(sortie, "detections.csv")
    if a.sans_mesure:
        index = pd.read_csv(fichier_index)
        detections = pd.read_csv(fichier_detections)
    else:
        index = etude.lire_index(JEU)
        print("{} hologrammes, {}".format(len(index), titre), flush=True)
        detections, _ = etude.mesure(index, a.K, a.focus, a.passe_bas)
        index.to_csv(fichier_index, index=False)
        detections.to_csv(fichier_detections, index=False)

    # 2. classement: celui de l'etude principale (pas de temoins, donc pas de largeurs)
    largeurs = pd.DataFrame(columns=["jeu", "case", "rep"])
    paires = etude.classement(index, detections, largeurs, min_voxels=0)
    paires["elevation"] = pd.cut(paires.angle_deg, ELEVATIONS, right=False,
                                 labels=NOMS_ELEVATIONS)
    paires.to_csv(os.path.join(sortie, "mesures.csv"), index=False)

    # 3. taux par distance, puis par distance et elevation; d50 et d90
    taux = taux_par_groupe(paires, ["d_um"])
    taux_elev = taux_par_groupe(paires, ["d_um", "elevation"])
    taux.to_csv(os.path.join(sortie, "taux_par_distance.csv"), index=False)
    taux_elev.to_csv(os.path.join(sortie, "taux_par_elevation.csv"), index=False)
    d5090 = {}
    for niveau in (0.5, 0.9):
        nom = "d{:.0f}".format(100 * niveau)
        d5090[nom + "_um"], d5090[nom + "_borne"] = etude.distance_au_niveau(
            taux.d_um, taux.taux, niveau)
    d5090 = pd.DataFrame([d5090])
    d5090.to_csv(os.path.join(sortie, "d50_d90.csv"), index=False)

    print("\nTaux de paires resolues par distance (intervalle de Wilson a 95 %)")
    print(taux[["d_um", "n", "resolues", "taux", "ic_bas", "ic_haut"]]
          .round(2).to_string(index=False))
    print("\nTaux par classe d'elevation de l'axe de la paire")
    print(taux_elev.pivot(index="d_um", columns="elevation", values="taux")
          .reindex(columns=NOMS_ELEVATIONS).round(2).to_string())
    l = d5090.iloc[0]
    print("\nd50 = {}{:.2f} um, d90 = {}{:.2f} um ('>' : jamais atteint a 20 um)".format(
        l.d50_borne, l.d50_um, l.d90_borne, l.d90_um))
    print("Repartition des categories, toutes paires:")
    print(paires.categorie.value_counts().reindex(list(etude.CATEGORIES), fill_value=0)
          .to_string())
    print("Fausses detections hors de la boite: {} sur {} hologrammes".format(
        int(paires.n_hors.sum()), len(paires)))

    etude.style_graphes()
    graphe(taux, taux_elev, d5090, sortie, titre)
    print("\nresultats dans {}".format(sortie))
    return 0


if __name__ == "__main__":
    sys.exit(main())
