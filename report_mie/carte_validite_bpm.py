# -*- coding: utf-8 -*-

"""
Filename: carte_validite_bpm.py

Description:
Carte de validite du simulateur BPM de Simu-Bacteria-Holograms: pour quels objets la BPM
reproduit-elle l'hologramme exact de Lorenz-Mie, et donc la position que trouve HOLOTRACKER?

On balaie l'indice et le diametre d'une sphere unique, de l'objet faible des bacteries (n = 1,354)
a la bille de polystyrene des experiences (n = 1,58, 1,9 um). Ce qui gouverne la validite de la
BPM est le regime de diffusion, resume par le dephasage a travers l'objet:

    delta_phi = 2 pi (n_sphere - n_milieu) d / lambda

0,15 a 0,35 rad pour une bacterie (n = 1,354, 0,8 a 1,5 um d'epaisseur), 4,7 rad pour la bille.
Une sphere de l'indice des bacteries est dans leur regime de diffusion: si la BPM y reproduit Mie,
elle est valide pour les hologrammes de bacteries, meme si leur forme differe.

Pour chaque (indice, diametre, distance zc):
  - hologramme BPM par le simulateur lui-meme (generer_bpm_sphere_unique.py, processus separe) ;
  - hologramme de Mie aux memes points (mie_hologramme.py) ;
  - franges: correlation, ecart quadratique relatif et rapport des contrastes maximaux, sur le
    contraste I - 1 dans un disque de 40 um ;
  - position du pic du critere de focus (comparaison_bpm_mie.pic_focus), sur les deux
    hologrammes, sans bruit, avec sum_size egal a la taille de l'objet sur l'image (impair le
    plus proche de d / 0,175 um): l'ecart BPM - Mie mesure ce que la BPM fausse pour notre usage.
    C'est la mesure principale: elle ne depend ni du seuil ni de la segmentation ;
  - position trouvee par le pipeline complet (seuil local MAD K = 25, CCL3D), a titre indicatif.
    Avec une sphere unique sans bruit, le seuil devient tres bas et la composante peut se souder
    aux franges tres contrastees pres du plan de l'hologramme (zc = 20 um): le barycentre est
    alors tire de plusieurs micrometres vers la camera, pour des raisons qui ne tiennent pas a
    la BPM.

Sorties, dans carte_validite_up4x4/ (masque sur-echantillonne comme les jeux de donnees):
    simulations_bpm/          hologrammes BPM
    simulations_mie/          hologrammes de Mie (cache, recalcules s'ils manquent)
    carte_validite.csv        une ligne par configuration
    carte_validite.png        les indicateurs en fonction du dephasage

Usage:
    python report_mie/carte_validite_bpm.py
    python report_mie/carte_validite_bpm.py --figures     (refait la figure depuis le CSV)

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

import comparaison_bpm_mie as comp          # localise, pipeline HOLOTRACKER, constantes
import mie_hologramme as mie

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INDICES = [1.354, 1.40, 1.45, 1.50, 1.58]
DIAMETRES_UM = [0.8, 1.5, 1.9]
DISTANCES_UM = [20, 40]
# masque sur-echantillonne 4 fois en XY et en Z, comme les jeux de donnees de l'article
# (BACTERIA, SPHERE_PAIRS...). La premiere carte (carte_validite/, 2026-12-04) avait 2 en XY
# et 8 en Z, la valeur par defaut du simulateur de spheres.
UPSCALE_XY, UPSCALE_Z = 4, 4
SORTIE = os.path.join(ICI, "carte_validite_up{}x{}".format(UPSCALE_XY, UPSCALE_Z))
SIMULATIONS = os.path.join(SORTIE, "simulations_bpm")
SIMULATIONS_MIE = os.path.join(SORTIE, "simulations_mie")
DX = comp.DX
TAILLE = comp.TAILLE

# regimes de l'article, pour la figure
PHASE_BACTERIES = (2 * np.pi * (1.354 - 1.33) * 0.7e-6 / 660e-9,
                   2 * np.pi * (1.354 - 1.33) * 1.6e-6 / 660e-9)
PHASE_BILLES = 2 * np.pi * (1.58 - 1.33) * 1.9e-6 / 660e-9


def prefixe(n, d_um):
    return "n{:g}_d{:g}_".format(n, d_um)


def sum_size_objet(d_um):
    """Impair le plus proche de la taille de l'objet en pixels (la regle de l'article)."""
    return max(3, int(2 * round((d_um / (DX * 1e6) - 1) / 2) + 1))


def genere_bpm_manquants():
    for n in INDICES:
        for d_um in DIAMETRES_UM:
            p = prefixe(n, d_um)
            manquants = [z for z in DISTANCES_UM if not os.path.exists(
                os.path.join(SIMULATIONS, "{}bpm_z{:g}.npy".format(p, z)))]
            if manquants:
                subprocess.run([sys.executable, os.path.join(ICI, "generer_bpm_sphere_unique.py")]
                               + [str(z) for z in manquants]
                               + ["--rayon", repr(d_um * 0.5e-6), "--indice", repr(n),
                                  "--sortie", SIMULATIONS, "--prefixe", p,
                                  "--upscale", str(UPSCALE_XY), str(UPSCALE_Z)],
                               check=True, stdout=subprocess.DEVNULL)
                print("BPM", p, "fait", flush=True)


def mesure():
    genere_bpm_manquants()
    lignes = []
    for n in INDICES:
        for d_um in DIAMETRES_UM:
            p = prefixe(n, d_um)
            params = json.load(open(os.path.join(SIMULATIONS, p + "parametres.json")))
            x0, y0 = params["x0"], params["y0"]
            j, i = np.meshgrid(np.arange(TAILLE), np.arange(TAILLE))
            disque = np.hypot(j * DX - x0, i * DX - y0) <= comp.RAYON_DISQUE
            ss = sum_size_objet(d_um)
            for zc_um in DISTANCES_UM:
                zc = zc_um * 1e-6
                h_bpm = np.load(os.path.join(SIMULATIONS, "{}bpm_z{:g}.npy".format(p, zc_um)))
                cache = os.path.join(SIMULATIONS_MIE, "{}mie_z{:g}.npy".format(p, zc_um))
                if os.path.exists(cache):
                    h_mie = np.load(cache)
                else:
                    h_mie, _ = mie.hologramme_mie(x0, y0, zc, d_um * 0.5e-6, n, comp.N_MILIEU,
                                                  comp.LAMBDA, DX, TAILLE)
                    os.makedirs(SIMULATIONS_MIE, exist_ok=True)
                    np.save(cache, h_mie)
                c_b, c_m = h_bpm[disque] - 1.0, h_mie[disque] - 1.0
                ligne = dict(indice=n, diametre_um=d_um, zc_um=zc_um, sum_size=ss,
                             dephasage_rad=2 * np.pi * (n - comp.N_MILIEU) * d_um * 1e-6 / comp.LAMBDA,
                             correlation=np.corrcoef(c_b, c_m)[0, 1],
                             ecart_relatif=np.sqrt(np.mean((c_b - c_m) ** 2) / np.mean(c_m ** 2)),
                             rapport_contraste=np.abs(c_b).max() / np.abs(c_m).max())
                vrai = np.array([x0, y0, zc])
                for nom, h in (("bpm", h_bpm), ("mie", h_mie)):
                    pic = comp.pic_focus(h, vrai, ss)
                    for axe, col in enumerate("xyz"):
                        ligne["pic_e{}_{}_um".format(col, nom)] = (pic[axe] - vrai[axe]) * 1e6
                for nom, h in (("bpm", h_bpm), ("mie", h_mie)):
                    pos, n_det = comp.localise(h, vrai, ss)
                    for axe, col in enumerate("xyz"):
                        ligne["e{}_{}_um".format(col, nom)] = (
                            (pos[axe] - vrai[axe]) * 1e6 if pos is not None else np.nan)
                    ligne["detections_" + nom] = n_det
                ligne["pic_dz_bpm_moins_mie_um"] = ligne["pic_ez_bpm_um"] - ligne["pic_ez_mie_um"]
                ligne["pic_dxy_bpm_moins_mie_um"] = np.hypot(
                    ligne["pic_ex_bpm_um"] - ligne["pic_ex_mie_um"],
                    ligne["pic_ey_bpm_um"] - ligne["pic_ey_mie_um"])
                ligne["dz_bpm_moins_mie_um"] = ligne["ez_bpm_um"] - ligne["ez_mie_um"]
                ligne["dxy_bpm_moins_mie_um"] = np.hypot(ligne["ex_bpm_um"] - ligne["ex_mie_um"],
                                                         ligne["ey_bpm_um"] - ligne["ey_mie_um"])
                lignes.append(ligne)
                print("n = {:<6g} d = {:<4g} um zc = {:>3g} um  dphi = {:5.2f} rad  corr {:.4f}"
                      "  contraste BPM/Mie {:.3f}  pic z: BPM {:+.3f} Mie {:+.3f} um".format(
                          n, d_um, zc_um, ligne["dephasage_rad"], ligne["correlation"],
                          ligne["rapport_contraste"], ligne["pic_ez_bpm_um"],
                          ligne["pic_ez_mie_um"]),
                      flush=True)
    return pd.DataFrame(lignes)


def figure(d):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "font.size": 10})
    marqueurs = {0.8: "o", 1.5: "s", 1.9: "D"}
    couleurs = {20: "#257de0", 40: "#f47230"}
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.4))
    panneaux = (("correlation", "(a) correlation des franges BPM-Mie", None),
                ("rapport_contraste", "(b) contraste maximal BPM / Mie", 1.0),
                ("pic_ez_mie_um", "(c) pic du critere de focus - centre vrai,\nhologramme exact Mie (um)", 0.0),
                ("pic_dz_bpm_moins_mie_um", "(d) ecart axial BPM - Mie\ndu pic du critere (um)", 0.0))
    for ax, (col, titre, ref) in zip(axes, panneaux):
        ax.axvspan(*PHASE_BACTERIES, color="#00b894", alpha=0.15, label="bacteries")
        ax.axvline(PHASE_BILLES, color="#d63384", linewidth=1, linestyle="--",
                   label="billes de polystyrene")
        if ref is not None:
            ax.axhline(ref, color="#9c9c9c", linewidth=0.8)
        for (d_um, zc_um), g in d.groupby(["diametre_um", "zc_um"]):
            g = g.sort_values("dephasage_rad")
            ax.plot(g.dephasage_rad, g[col], marker=marqueurs[d_um], color=couleurs[zc_um],
                    linewidth=0.8, markersize=5,
                    label="d = {:g} um, zc = {:g} um".format(d_um, zc_um))
        ax.set_xscale("log")
        ax.set_xlabel("dephasage a travers la sphere (rad)")
        ax.set_title(titre, fontsize=9.5)
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle("Carte de validite du simulateur BPM : sphere unique, indice de 1,354 a 1,58,"
                 " diametre de 0,8 a 1,9 um")
    fig.tight_layout()
    fig.savefig(os.path.join(SORTIE, "carte_validite.png"), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(SORTIE, exist_ok=True)
    chemin = os.path.join(SORTIE, "carte_validite.csv")
    if "--figures" in sys.argv:
        d = pd.read_csv(chemin)
    else:
        d = mesure()
        d.to_csv(chemin, index=False)
    figure(d)
    print(d[["indice", "diametre_um", "zc_um", "dephasage_rad", "correlation", "ecart_relatif",
             "rapport_contraste", "pic_ez_mie_um", "pic_ez_bpm_um", "pic_dz_bpm_moins_mie_um",
             "pic_dxy_bpm_moins_mie_um", "ez_mie_um", "ez_bpm_um"]].round(3).to_string(index=False))
    print("resultats dans", SORTIE)


if __name__ == "__main__":
    main()
