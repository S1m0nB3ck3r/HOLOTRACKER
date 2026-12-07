# -*- coding: utf-8 -*-

"""
Filename: convergence_pas_z.py

Description:
Convergence du simulateur BPM avec le pas de propagation step_z.

Le simulateur ecrit l'objet dans un masque binaire: un voxel est dans l'objet si le centre de sa
tranche y est. Avec un pas de 0,5 um, une sphere de 0,8 um centree sur un plan n'occupe qu'une
tranche (epaisseur optique 0,5 um au lieu de 0,8 um); decalee de 0,2 um, elle en occupe deux
(1,0 um). Une bacterie couchee de 0,7 a 0,9 um d'epaisseur est dans le meme cas, avec un z tire au
hasard: son epaisseur optique vaut 0,5 ou 1,0 um selon sa position.

On compare a Lorenz-Mie, pour des pas de 0,5, 0,25 et 0,125 um:
  - une sphere sur un plan de la grille (zc = 20 um) et hors plan (zc = 20,2 um) ;
  - trois objets: bacterie 0,8 um et 1,5 um (n = 1,354), bille de polystyrene (1,58, 1,9 um).
Indicateurs: correlation des franges, rapport des contrastes BPM / Mie, ecart BPM - Mie du pic
du critere de focus (comme dans carte_validite_bpm.py).

Le volume fait 50 um de profondeur (z_size * pas): assez pour une sphere a 20 um du plan de
l'hologramme, et 400 tranches au pas le plus fin tiennent dans la memoire du GPU.

Sorties, dans convergence_pas_z/: convergence_pas_z.csv, convergence_pas_z.png, hologrammes.

Usage:
    python report_mie/convergence_pas_z.py
    python report_mie/convergence_pas_z.py --figures     (refait la figure depuis le CSV)

Author: Simon BECKER
License: GNU General Public License v3.0
"""

import json
import os
import subprocess
import sys

import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)

import comparaison_bpm_mie as comp
import mie_hologramme as mie
from carte_validite_bpm import sum_size_objet

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OBJETS = [(1.354, 0.8), (1.354, 1.5), (1.58, 1.9)]       # (indice, diametre en um)
PAS_UM = [0.5, 0.25, 0.125]
DISTANCES_UM = [20.0, 20.2]                                # sur un plan, puis hors plan
PROFONDEUR = 50e-6
SORTIE = os.path.join(ICI, "convergence_pas_z")
DX = comp.DX
TAILLE = comp.TAILLE


def nom(n, d_um, pas_um):
    return "n{:g}_d{:g}_pas{:g}_".format(n, d_um, pas_um)


def hologramme_bpm(n, d_um, pas_um, zc_um):
    dossier = os.path.join(SORTIE, "simulations_bpm")
    p = nom(n, d_um, pas_um)
    chemin = os.path.join(dossier, "{}bpm_z{:g}.npy".format(p, zc_um))
    if not os.path.exists(chemin):
        z_size = int(round(PROFONDEUR / (pas_um * 1e-6)))
        subprocess.run([sys.executable, os.path.join(ICI, "generer_bpm_sphere_unique.py"),
                        str(zc_um), "--rayon", repr(d_um * 0.5e-6), "--indice", repr(n),
                        "--pas", repr(pas_um * 1e-6), "--z-size", str(z_size),
                        "--sortie", dossier, "--prefixe", p],
                       check=True, stdout=subprocess.DEVNULL)
        print("BPM", p, zc_um, "fait", flush=True)
    params = json.load(open(os.path.join(dossier, p + "parametres.json")))
    return np.load(chemin), params["x0"], params["y0"]


def hologramme_de_mie(n, d_um, zc_um, x0, y0):
    dossier = os.path.join(SORTIE, "simulations_mie")
    chemin = os.path.join(dossier, "n{:g}_d{:g}_mie_z{:g}.npy".format(n, d_um, zc_um))
    if not os.path.exists(chemin):
        h, _ = mie.hologramme_mie(x0, y0, zc_um * 1e-6, d_um * 0.5e-6, n, comp.N_MILIEU,
                                  comp.LAMBDA, DX, TAILLE)
        os.makedirs(dossier, exist_ok=True)
        np.save(chemin, h)
    return np.load(chemin)


def mesure():
    lignes = []
    for n, d_um in OBJETS:
        ss = sum_size_objet(d_um)
        for zc_um in DISTANCES_UM:
            for pas_um in PAS_UM:
                h_bpm, x0, y0 = hologramme_bpm(n, d_um, pas_um, zc_um)
                h_mie = hologramme_de_mie(n, d_um, zc_um, x0, y0)
                j, i = np.meshgrid(np.arange(TAILLE), np.arange(TAILLE))
                disque = np.hypot(j * DX - x0, i * DX - y0) <= comp.RAYON_DISQUE
                c_b, c_m = h_bpm[disque] - 1.0, h_mie[disque] - 1.0
                vrai = np.array([x0, y0, zc_um * 1e-6])
                pic_bpm = comp.pic_focus(h_bpm, vrai, ss)
                pic_mie = comp.pic_focus(h_mie, vrai, ss)
                ligne = dict(indice=n, diametre_um=d_um, zc_um=zc_um, pas_um=pas_um,
                             correlation=np.corrcoef(c_b, c_m)[0, 1],
                             ecart_relatif=np.sqrt(np.mean((c_b - c_m) ** 2) / np.mean(c_m ** 2)),
                             rapport_contraste=np.abs(c_b).max() / np.abs(c_m).max(),
                             pic_ez_bpm_um=(pic_bpm[2] - vrai[2]) * 1e6,
                             pic_ez_mie_um=(pic_mie[2] - vrai[2]) * 1e6)
                ligne["pic_dz_bpm_moins_mie_um"] = ligne["pic_ez_bpm_um"] - ligne["pic_ez_mie_um"]
                lignes.append(ligne)
                print("n = {:<6g} d = {:<4g} zc = {:<5g} pas = {:<6g} corr {:.4f}  contraste {:.3f}"
                      "  pic BPM - Mie {:+.3f} um".format(
                          n, d_um, zc_um, pas_um, ligne["correlation"],
                          ligne["rapport_contraste"], ligne["pic_dz_bpm_moins_mie_um"]),
                      flush=True)
    return pd.DataFrame(lignes)


def figure(d):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "font.size": 10})
    couleurs = {(1.354, 0.8): "#00b894", (1.354, 1.5): "#257de0", (1.58, 1.9): "#d63384"}
    styles = {20.0: "-", 20.2: "--"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    panneaux = (("correlation", "(a) correlation des franges BPM-Mie", None),
                ("rapport_contraste", "(b) contraste maximal BPM / Mie", 1.0),
                ("pic_dz_bpm_moins_mie_um", "(c) ecart axial BPM - Mie du pic du critere (um)", 0.0))
    for ax, (col, titre, ref) in zip(axes, panneaux):
        if ref is not None:
            ax.axhline(ref, color="#9c9c9c", linewidth=0.8)
        for (n, d_um, zc_um), g in d.groupby(["indice", "diametre_um", "zc_um"]):
            g = g.sort_values("pas_um")
            ax.plot(g.pas_um, g[col], marker="o", color=couleurs[(n, d_um)],
                    linestyle=styles[zc_um], linewidth=1, markersize=5,
                    label="n = {:g}, d = {:g} um, zc = {:g} um".format(n, d_um, zc_um))
        ax.set_xscale("log", base=2)
        ax.set_xticks(PAS_UM)
        ax.set_xticklabels(["{:g}".format(p) for p in PAS_UM])
        ax.set_xlabel("pas de propagation step_z (um)")
        ax.set_title(titre, fontsize=9.5)
    axes[1].legend(fontsize=7, frameon=False)
    fig.suptitle("Convergence de la BPM avec le pas : sphere unique comparee a Lorenz-Mie"
                 " (trait plein : centre sur un plan ; tirets : decale de 0,2 um)")
    fig.tight_layout()
    fig.savefig(os.path.join(SORTIE, "convergence_pas_z.png"), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(SORTIE, exist_ok=True)
    chemin = os.path.join(SORTIE, "convergence_pas_z.csv")
    if "--figures" in sys.argv:
        d = pd.read_csv(chemin)
    else:
        d = mesure()
        d.to_csv(chemin, index=False)
    figure(d)
    print(d.round(3).to_string(index=False))
    print("resultats dans", SORTIE)


if __name__ == "__main__":
    main()
