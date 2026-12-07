# -*- coding: utf-8 -*-

"""
Filename: comparaison_bpm_mie.py

Description:
Validation du simulateur BPM (multislice) de Simu-Bacteria-Holograms par la theorie exacte de
Lorenz-Mie, sur une sphere unique: la seule configuration ou les deux calculs doivent donner le
meme hologramme (avec plusieurs spheres, la somme des champs de Mie ignore la diffusion
multiple, que la BPM prend en compte).

Sphere de polystyrene de 1,9 um (n = 1,58) dans l'eau (n = 1,33), lambda = 660 nm, pixel objet
0,175 um (camera de 7 um, x40), a plusieurs distances zc du plan de l'hologramme.

Pour chaque distance:
  1. hologramme BPM, par le simulateur lui-meme (generer_bpm_sphere_unique.py, dans un
     processus separe), sans bruit ;
  2. hologramme de Mie aux memes points (mie_hologramme.py), vectoriel et scalaire ;
  3. comparaison des franges, sur le contraste c = I - 1, dans un disque de 40 um autour de la
     sphere: ecart quadratique relatif rms(c_BPM - c_Mie) / rms(c_Mie), et correlation ;
  4. localisation par HOLOTRACKER Locate (spectre angulaire, passe-haut 15, SUM_OF_VARIANCE,
     sum_size 11 = taille de la sphere sur l'image, seuil local MAD K = 25, CCL3D, barycentre),
     sans bruit puis avec le bruit capteur des simulations (ecart-type 0,015, le meme tirage
     pour les deux hologrammes). L'ecart entre les deux positions trouvees est ce qui compte
     pour l'usage du simulateur: valider le pipeline.

Sorties, dans resultats/:
    comparaison.csv              une ligne par distance
    profils_radiaux.png          profil azimutal du contraste, BPM et Mie, par distance
    hologrammes_z<zc>.png        BPM, Mie et difference, pour une distance
    synthese.png                 accord des franges et erreur axiale de HOLOTRACKER, selon zc

Usage:
    python report_mie/comparaison_bpm_mie.py            (genere les BPM manquants, puis compare)
    python report_mie/comparaison_bpm_mie.py --figures  (refait synthese.png depuis comparaison.csv)

Author: Simon BECKER
License: GNU General Public License v3.0
"""

import json
import os
import subprocess
import sys

import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
sys.path.insert(0, ICI)
sys.path.insert(0, os.path.join(RACINE, "report_benchmark"))

import mie_hologramme as mie
import benchmark as bp          # pipeline HOLOTRACKER (et CUPY_ACCELERATORS)

import cupy as cp
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import focus
import propagation as propag

DISTANCES_UM = [10, 20, 40, 60, 80]
RAYON, N_SPHERE, N_MILIEU, LAMBDA = 0.95e-6, 1.58, 1.33, 660e-9
DX = bp.DX                                   # 0,175 um
TAILLE = bp.NB_PIX                           # 1024
RAYON_DISQUE = 40e-6                         # zone de comparaison des franges
SUM_SIZE_SPHERE = 11                         # 1,9 um / 0,175 um
K_SEUIL = 25.0
BRUIT = 0.015
SORTIE = os.path.join(ICI, "resultats")
SIMULATIONS = os.path.join(ICI, "simulations_bpm")


def bpm(zc_um):
    chemin = os.path.join(SIMULATIONS, "bpm_z{:g}.npy".format(zc_um))
    return np.load(chemin).astype(np.float32)


def volume_focus(h, sum_size):
    """Volume de focus HOLOTRACKER (spectre angulaire, passe-haut 15, SUM_OF_VARIANCE), sur GPU."""
    h_net = h / h.mean()
    bufs = [cp.zeros((TAILLE, TAILLE), dtype=t) for t in
            (cp.complex64,) * 3 + (cp.float32,) + (cp.complex64,) * 2]
    d_volume = cp.zeros((bp.NB_PLANE, TAILLE, TAILLE), dtype=cp.float32)
    propag.volume_propag_angular_spectrum_to_module(
        cp.asarray(h_net), *bufs, d_volume, LAMBDA / N_MILIEU, bp.banc.MAGNIFICATION,
        bp.banc.PIX_SIZE, TAILLE, TAILLE, bp.DISTANCE_INI, bp.DZ, bp.NB_PLANE, 15, 0)
    focus.focus(d_volume, d_volume, sum_size, bp.TYPE_FOCUS)
    del bufs
    return d_volume


def pic_focus(h, vrai, sum_size=SUM_SIZE_SPHERE, demi_xy=2e-6, demi_z=15e-6,
              fenetre_xy=1e-6, fenetre_z=2e-6):
    """Ou le critere de focus culmine autour de la sphere, sans seuil ni segmentation (m).

    On cherche le maximum du critere dans une boite de +/- demi_xy en lateral et +/- demi_z en
    axial autour de la position vraie, puis on prend le barycentre du critere (moins la mediane
    de la boite) dans une fenetre de +/- fenetre_xy et +/- fenetre_z autour de ce maximum. C'est
    ce que "voit" le critere, independamment du seuil: la bonne mesure pour comparer deux
    hologrammes d'un meme objet isole.
    """
    d_volume = volume_focus(h, sum_size)
    i0, j0 = int(round(vrai[1] / DX)), int(round(vrai[0] / DX))
    k0 = int(round((vrai[2] - bp.DISTANCE_INI) / bp.DZ))
    rxy, rz = int(round(demi_xy / DX)), int(round(demi_z / bp.DZ))
    zs = slice(max(k0 - rz, 0), min(k0 + rz + 1, bp.NB_PLANE))
    boite = cp.asnumpy(d_volume[zs, i0 - rxy:i0 + rxy + 1, j0 - rxy:j0 + rxy + 1])
    del d_volume
    cp.get_default_memory_pool().free_all_blocks()
    k, i, j = np.unravel_index(np.argmax(boite), boite.shape)
    fz, fxy = int(round(fenetre_z / bp.DZ)), int(round(fenetre_xy / DX))
    ks = slice(max(k - fz, 0), k + fz + 1)
    is_, js = slice(max(i - fxy, 0), i + fxy + 1), slice(max(j - fxy, 0), j + fxy + 1)
    poids = np.clip(boite[ks, is_, js] - np.median(boite), 0, None)
    kk, ii, jj = np.meshgrid(np.arange(boite.shape[0])[ks], np.arange(boite.shape[1])[is_],
                             np.arange(boite.shape[2])[js], indexing="ij")
    s = poids.sum()
    k_c, i_c, j_c = (kk * poids).sum() / s, (ii * poids).sum() / s, (jj * poids).sum() / s
    return np.array([(j0 - rxy + j_c) * DX, (i0 - rxy + i_c) * DX,
                     bp.DISTANCE_INI + (zs.start + k_c) * bp.DZ])


def localise(h, vrai, sum_size=SUM_SIZE_SPHERE):
    """Position trouvee par HOLOTRACKER (seuil local MAD, CCL3D) la plus proche de la vraie (m)."""
    d_volume = volume_focus(h, sum_size)
    d_binaire = cp.zeros((bp.NB_PLANE, TAILLE, TAILLE), dtype=cp.bool_)
    stats = bp.statistiques(d_volume, 64, 25, [])
    seuil = bp.seuil_pour("local MAD", K_SEUIL, d_volume, stats, 64, 25)
    det = bp.detecte(d_volume, d_binaire, seuil)
    del d_volume, d_binaire, seuil, stats
    cp.get_default_memory_pool().free_all_blocks()
    if len(det) == 0:
        return None, 0
    i = np.argmin(np.linalg.norm(det - vrai, axis=1))
    return det[i], len(det)


def profil_radial(c, x0, y0, pas=0.175e-6, r_max=40e-6):
    j, i = np.meshgrid(np.arange(c.shape[1]), np.arange(c.shape[0]))
    r = np.hypot(j * DX - x0, i * DX - y0)
    bords = np.arange(0, r_max + pas, pas)
    indice = np.digitize(r.ravel(), bords) - 1
    garde = (indice >= 0) & (indice < len(bords) - 1)
    somme = np.bincount(indice[garde], weights=c.ravel()[garde], minlength=len(bords) - 1)
    nombre = np.bincount(indice[garde], minlength=len(bords) - 1)
    return 0.5 * (bords[1:] + bords[:-1]), somme / np.maximum(nombre, 1)


def figure_synthese(d):
    """Trois panneaux selon la distance zc: franges, contraste, erreur axiale de localisation."""
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "font.size": 10})
    bleu, orange = "#257de0", "#f47230"
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    ax = axes[0]
    ax.plot(d.zc_um, d.correlation_vectoriel, "o-", color=bleu, label="correlation BPM-Mie")
    ax.plot(d.zc_um, d.ecart_relatif_vectoriel, "s--", color=orange,
            label="ecart quadratique relatif")
    ax.set_ylim(0, 1.05)
    ax.set_title("(a) accord des franges (disque de 40 um)")
    ax.legend(frameon=False, fontsize=8, loc="center right")

    ax = axes[1]
    ax.plot(d.zc_um, d.contraste_max_mie, "o-", color=bleu, label="Lorenz-Mie (exact)")
    ax.plot(d.zc_um, d.contraste_max_bpm, "s--", color=orange, label="BPM")
    ax.set_ylim(bottom=0)
    ax.set_title("(b) contraste maximal |I - 1|")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[2]
    ax.plot(d.zc_um, d.ez_mie_um, "o-", color=bleu, label="z trouve, hologramme Mie")
    ax.plot(d.zc_um, d.ez_bpm_um, "s--", color=orange, label="z trouve, hologramme BPM")
    ax.plot(d.zc_um, d.ex_mie_um, "o:", color=bleu, markersize=4, alpha=0.6,
            label="x trouve, Mie (latéral)")
    ax.plot(d.zc_um, d.ex_bpm_um, "s:", color=orange, markersize=4, alpha=0.6,
            label="x trouve, BPM (latéral)")
    ax.axhline(0, color="#9c9c9c", linewidth=0.8)
    ax.set_title("(c) erreur de localisation de HOLOTRACKER")
    ax.set_ylabel("position trouvee - centre vrai (um)")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")

    for ax in axes:
        ax.set_xlabel("distance sphere - plan de l'hologramme zc (um)")
        ax.set_xticks(d.zc_um)
    fig.suptitle("Sphere de polystyrene de 1,9 um (n = 1,58) dans l'eau : simulateur BPM contre "
                 "Lorenz-Mie")
    fig.tight_layout()
    fig.savefig(os.path.join(SORTIE, "synthese.png"), dpi=150)
    plt.close(fig)


def main():
    if "--figures" in sys.argv:
        figure_synthese(pd.read_csv(os.path.join(SORTIE, "comparaison.csv")))
        return
    os.makedirs(SORTIE, exist_ok=True)
    manquants = [z for z in DISTANCES_UM
                 if not os.path.exists(os.path.join(SIMULATIONS, "bpm_z{:g}.npy".format(z)))]
    if manquants:
        print("generation BPM pour zc =", manquants, flush=True)
        subprocess.run([sys.executable, os.path.join(ICI, "generer_bpm_sphere_unique.py")]
                       + [str(z) for z in manquants], check=True)
    p = json.load(open(os.path.join(SIMULATIONS, "parametres.json")))
    x0, y0 = p["x0"], p["y0"]

    j, i = np.meshgrid(np.arange(TAILLE), np.arange(TAILLE))
    disque = np.hypot(j * DX - x0, i * DX - y0) <= RAYON_DISQUE
    rng = np.random.default_rng(0)
    lignes, profils = [], {}
    for zc_um in DISTANCES_UM:
        zc = zc_um * 1e-6
        h_bpm = bpm(zc_um)
        h_vec, h_sca = mie.hologramme_mie(x0, y0, zc, RAYON, N_SPHERE, N_MILIEU, LAMBDA, DX, TAILLE)
        ligne = dict(zc_um=zc_um)
        for nom, h_mie in (("vectoriel", h_vec), ("scalaire", h_sca)):
            c_b, c_m = h_bpm[disque] - 1.0, h_mie[disque] - 1.0
            ligne["ecart_relatif_" + nom] = np.sqrt(np.mean((c_b - c_m) ** 2) / np.mean(c_m ** 2))
            ligne["correlation_" + nom] = np.corrcoef(c_b, c_m)[0, 1]
        ligne["contraste_max_bpm"] = float(np.abs(h_bpm[disque] - 1).max())
        ligne["contraste_max_mie"] = float(np.abs(h_vec[disque] - 1).max())

        # localisation, sans puis avec bruit (meme tirage pour les deux)
        vrai = np.array([x0, y0, zc])
        bruit = rng.normal(0.0, BRUIT, (TAILLE, TAILLE)).astype(np.float32)
        for suffixe, b in (("", 0.0), ("_bruit", bruit)):
            for nom, h in (("bpm", h_bpm), ("mie", h_vec)):
                pos, n_det = localise(h + b, vrai)
                for axe, col in enumerate("xyz"):
                    ligne["e{}_{}{}_um".format(col, nom, suffixe)] = (
                        (pos[axe] - vrai[axe]) * 1e6 if pos is not None else np.nan)
                ligne["detections_{}{}".format(nom, suffixe)] = n_det
        lignes.append(ligne)
        profils[zc_um] = (profil_radial(h_bpm - 1, x0, y0), profil_radial(h_vec - 1, x0, y0))
        print("zc = {:>4g} um  ecart relatif {:.3f} (correlation {:.4f})   z trouve: BPM {:+.3f},"
              " Mie {:+.3f} um".format(zc_um, ligne["ecart_relatif_vectoriel"],
                                       ligne["correlation_vectoriel"], ligne["ez_bpm_um"],
                                       ligne["ez_mie_um"]), flush=True)

        if zc_um == 20:
            fen = slice(512 - 160, 512 + 160)
            fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
            etendue = [-160 * DX * 1e6, 160 * DX * 1e6] * 2
            for ax, img, titre in zip(axes, (h_bpm, h_vec, h_bpm - h_vec),
                                      ("BPM (simulateur)", "Lorenz-Mie (exact)", "BPM - Mie")):
                v = np.abs(img[fen, fen] - (0 if titre == "BPM - Mie" else 1)).max()
                centre = 0 if titre == "BPM - Mie" else 1
                im = ax.imshow(img[fen, fen], cmap="RdBu_r", vmin=centre - v, vmax=centre + v,
                               extent=etendue)
                ax.set_title(titre)
                ax.set_xlabel("x (um)")
                fig.colorbar(im, ax=ax, fraction=0.046)
            axes[0].set_ylabel("y (um)")
            fig.suptitle("Sphere de polystyrene de 1,9 um, a {} um du plan de l'hologramme".format(zc_um))
            fig.tight_layout()
            fig.savefig(os.path.join(SORTIE, "hologrammes_z{}.png".format(zc_um)), dpi=150)
            plt.close(fig)

    d = pd.DataFrame(lignes)
    d.to_csv(os.path.join(SORTIE, "comparaison.csv"), index=False)
    figure_synthese(d)
    print(d.round(4).to_string(index=False))

    fig, axes = plt.subplots(len(DISTANCES_UM), 1, figsize=(9, 2.3 * len(DISTANCES_UM)), sharex=True)
    for ax, zc_um in zip(axes, DISTANCES_UM):
        (r, cb), (_, cm) = profils[zc_um]
        ax.plot(r * 1e6, cm, color="#257de0", linewidth=1.6, label="Lorenz-Mie")
        ax.plot(r * 1e6, cb, color="#f47230", linewidth=1.0, linestyle="--", label="BPM")
        ax.axhline(0, color="#9c9c9c", linewidth=0.6)
        ax.set_ylabel("I - 1")
        ax.set_title("zc = {} um".format(zc_um), fontsize=9, loc="left")
    axes[0].legend(frameon=False, fontsize=8)
    axes[-1].set_xlabel("distance au centre de la sphere, dans le plan de l'hologramme (um)")
    fig.suptitle("Profil azimutal du contraste de l'hologramme, sphere de 1,9 um")
    fig.tight_layout()
    fig.savefig(os.path.join(SORTIE, "profils_radiaux.png"), dpi=150)
    plt.close(fig)
    print("resultats dans", SORTIE)


if __name__ == "__main__":
    main()
