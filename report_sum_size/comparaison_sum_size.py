# -*- coding: utf-8 -*-

"""
Filename: comparaison_sum_size.py

Description:
Rassemble les sept passages de benchmark.py faits pour sum_size = 5 a 17 (seuil
global sigma, passe-haut 15, sans zero padding, SUM_OF_VARIANCE) et trace la detection et la
precision de localisation en fonction de sum_size.

Lit, dans ce repertoire, resultats_ss<sum_size>_hp15_m64x25_global-sigma/K_optimal_par_densite.csv
et K_unique.csv. Ecrit:
    sum_size_resume.csv          une ligne par (sum_size, densite)
    sum_size_detection.png       F1 (K par densite et K unique) et rappel des couchees
    sum_size_erreurs.png         erreur quadratique moyenne (RMSE) en XY et en Z

L'erreur quadratique moyenne d'un axe, RMSE = sqrt(<e^2>) = sqrt(biais^2 + ecart-type^2), donne
en un nombre l'erreur typique d'une detection, biais compris. En XY, on prend la RMSE par axe
lateral, sqrt((RMSE_x^2 + RMSE_y^2) / 2), pour qu'elle se compare directement a celle de Z.
Toutes densites confondues, chaque densite pese selon son nombre de detections appariees.

Usage:
    python report_sum_size/comparaison_sum_size.py

Author: Simon BECKER
License: GNU General Public License v3.0
"""

import glob
import os
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ICI = os.path.dirname(os.path.abspath(__file__))
PIXEL_OBJET_UM = 7.0 / 40.0             # 0,175 um au plan objet


def lire():
    lignes = []
    for dossier in glob.glob(os.path.join(ICI, "resultats_ss*_hp15_m64x25_global-sigma")):
        sum_size = int(re.search(r"resultats_ss(\d+)_", dossier).group(1))
        opt = pd.read_csv(os.path.join(dossier, "K_optimal_par_densite.csv"))
        uni = pd.read_csv(os.path.join(dossier, "K_unique.csv"))
        for (_, o), (_, u) in zip(opt.sort_values("densite").iterrows(),
                                  uni.sort_values("densite").iterrows()):
            lignes.append(dict(sum_size=sum_size, densite=o.densite, f1=o.f1,
                               f1_K_unique=u.f1, K_unique=u.K,
                               rappel_couchees=o.rappel_couchees,
                               appariees=o.appariees,
                               # <e^2> = biais^2 + ecart-type^2, par axe, en um^2
                               e2_x=1e12 * (o.biais_x ** 2 + o.ecart_type_x ** 2),
                               e2_y=1e12 * (o.biais_y ** 2 + o.ecart_type_y ** 2),
                               e2_z=1e12 * (o.biais_z ** 2 + o.ecart_type_z ** 2)))
    d = pd.DataFrame(lignes).sort_values(["sum_size", "densite"])
    d["rmse_xy_um"] = np.sqrt(0.5 * (d.e2_x + d.e2_y))
    d["rmse_z_um"] = np.sqrt(d.e2_z)
    return d


def rmse_toutes_densites(d):
    """RMSE XY et Z de toutes les detections appariees, par sum_size."""
    lignes = []
    for sum_size, g in d.groupby("sum_size"):
        poids = g.appariees / g.appariees.sum()
        lignes.append(dict(sum_size=sum_size,
                           rmse_xy_um=np.sqrt((poids * 0.5 * (g.e2_x + g.e2_y)).sum()),
                           rmse_z_um=np.sqrt((poids * g.e2_z).sum())))
    return pd.DataFrame(lignes).set_index("sum_size")


def main():
    d = lire()
    d.to_csv(os.path.join(ICI, "sum_size_resume.csv"), index=False)
    moyenne = d.groupby("sum_size").mean(numeric_only=True)
    global_ = rmse_toutes_densites(d)
    print(moyenne[["f1", "f1_K_unique", "K_unique", "rappel_couchees"]].join(global_)
          .round(3).to_string())

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "font.size": 10})
    densites = sorted(d.densite.unique())
    couleurs = plt.cm.viridis([i / (len(densites) - 1) * 0.9 for i in range(len(densites))])
    tailles = sorted(d.sum_size.unique())

    def axe_sum_size(ax):
        ax.set_xticks(tailles)
        ax.set_xlabel("sum_size (pixels)")
        haut = ax.secondary_xaxis("top", functions=(lambda s: s * PIXEL_OBJET_UM,
                                                    lambda u: u / PIXEL_OBJET_UM))
        haut.set_xlabel("fenetre au plan objet (um)")
        ax.axvline(9, color="#9c9c9c", linewidth=0.8, linestyle=":")   # la valeur retenue

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    axes[0].plot(moyenne.index, moyenne.f1, "o-", color="#257de0", label="K optimal par densite")
    axes[0].plot(moyenne.index, moyenne.f1_K_unique, "s--", color="#f47230",
                 markerfacecolor="white", label="K unique")
    axes[0].set_title("F1 moyen sur les 8 densites")
    axes[0].legend(frameon=False, fontsize=8)
    for densite, coul in zip(densites, couleurs):
        g = d[d.densite == densite]
        axes[1].plot(g.sum_size, g.f1, "o-", color=coul, markersize=4, label="N = {}".format(densite))
        axes[2].plot(g.sum_size, g.rappel_couchees, "o-", color=coul, markersize=4)
    axes[1].set_title("F1 par densite (K optimal)")
    axes[1].legend(frameon=False, fontsize=7.5, ncol=2, loc="lower center")
    axes[2].set_title("rappel des couchees (phi > 60 deg)")
    for ax in axes:
        axe_sum_size(ax)
    fig.suptitle("Detection selon la fenetre du critere - SUM_OF_VARIANCE, seuil global sigma,"
                 " passe-haut 15, sans zero padding")
    fig.tight_layout()
    fig.savefig(os.path.join(ICI, "sum_size_detection.png"), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for densite, coul in zip(densites, couleurs):
        g = d[d.densite == densite]
        axes[0].plot(g.sum_size, g.rmse_xy_um, "o-", color=coul, markersize=3.5, linewidth=1,
                     label="N = {}".format(densite))
        axes[1].plot(g.sum_size, g.rmse_z_um, "o-", color=coul, markersize=3.5, linewidth=1)
    axes[0].plot(global_.index, global_.rmse_xy_um, "s-", color="black", linewidth=2,
                 label="toutes densites")
    axes[1].plot(global_.index, global_.rmse_z_um, "s-", color="black", linewidth=2)
    axes[0].set_title("erreur quadratique moyenne en XY, par axe (um)")
    axes[1].set_title("erreur quadratique moyenne en Z (um)")
    axes[0].legend(frameon=False, fontsize=7.5, ncol=2)
    for ax in axes:
        axe_sum_size(ax)
        ax.set_ylim(bottom=0)
    fig.suptitle("Erreur de localisation selon la fenetre du critere, RMSE = sqrt(biais^2 + "
                 "ecart-type^2) (K optimal par densite)")
    fig.tight_layout()
    fig.savefig(os.path.join(ICI, "sum_size_erreurs.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
