# -*- coding: utf-8 -*-

"""
Filename: niveaux_bacteries.py

Description:
Les bacteries ressortent-elles du fond au meme niveau dans le film reel et dans les films simules ?

Meme pipeline pour tous les jeux, celui de code_locate/script_localisation_pipeline_local_MAD_CCL.py
aux reglages de reference (SUM_OF_VARIANCE, sum_size 9, seuil local MAD K = 25, passe-haut 15, pas de
passe-bas), chaque image divisee par la moyenne des 100 images de son film. Pour chaque objet detecte:

    niveau = (pic du focus dans la composante - fond de la maille) / sigma de la maille

fond = mediane et sigma = 1,4826 x MAD de la maille de 64 x 64 x 25 voxels (interpoles en trilineaire au
barycentre, comme le seuil). C'est l'unite de K: un objet n'est detecte que si son niveau depasse K = 25.
Le fond (mediane, sigma) est aussi rendu en valeur absolue: le volume de focus est calcule sur l'hologramme
divise par sa moyenne, donc ses valeurs sont comparables d'un jeu a l'autre.

Jeux (20 images chacun, une sur cinq):
    reel_1, reel_2, reel_3   fenetres 1, 2, 3 de Film REF 2 (HOLOGRAM_DATA/REEL/bacteria2), volume 0-119,5 um
    simu_fond_reel           SIMU FILM STATISTIQUE FOND REEL/SIMU_STAT_N050 (meme concentration que Film REF 2),
                             volume 30-149,5 um (distance volume-camera 30 um)
    simu_fond_uniforme       SIMU FILM STATISTIQUE/SIMU_STAT_N050, idem
Dans les simulations, chaque objet est apparie a la verite terrain (glouton, 3 um en XY, 5 um en Z): les
objets non apparies sont des fausses detections, ou, dans le jeu au fond reel, des bacteries reelles
immobiles du fond. Seuls les objets a plus de 10 um des bords comptent.

S'y ajoute, sans GPU, le residu du fond: ecart-type de I(t) / moyenne_t(I) - 1 pour l'hologramme, et pour
les fonds seuls de FONDS_STRUCTURES (ce qu'un fond qui change d'une image a l'autre laisse apres division
par la moyenne du film).

Sorties dans report_bruit_reel/: niveaux_objets.csv (un objet par ligne), niveaux_resume.csv,
niveaux_bacteries.png.

Usage (GPU, depuis la racine du depot):
    python report_bruit_reel/niveaux_bacteries.py

Author: Simon BECKER
License: GNU General Public License v3.0
"""

import os
import sys

import cupy as cp
import cupyx
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
sys.path.insert(0, os.path.join(RACINE, "code_locate"))
sys.path.insert(0, os.path.join(RACINE, "utils"))
from traitement_holo import read_image, lister_images, calc_holo_moyen
import propagation as propag
import focus
from focus import Focus_type
from CCL3D import mailles_fond_mad, calc_threshold_local, CCL3D, CCA_CUDA_float, type_threshold
import benchmark_detection as banc
from style_figures import style_serie

DONNEES = os.path.join(RACINE, "HOLOGRAM_DATA")
JEUX = [  # (nom, dossier, distance du premier plan en m, film simule ?)
    ("reel_1", os.path.join(DONNEES, "REEL", "bacteria2", "1"), 0.0, False),
    ("reel_2", os.path.join(DONNEES, "REEL", "bacteria2", "2"), 0.0, False),
    ("reel_3", os.path.join(DONNEES, "REEL", "bacteria2", "3"), 0.0, False),
    ("simu_fond_reel", os.path.join(DONNEES, "SIMULATION", "SIMU FILM STATISTIQUE FOND REEL", "SIMU_STAT_N050"),
     30e-6, True),
    ("simu_fond_uniforme", os.path.join(DONNEES, "SIMULATION", "SIMU FILM STATISTIQUE", "SIMU_STAT_N050"),
     30e-6, True),
]
FONDS = os.path.join(DONNEES, "REEL", "FONDS_STRUCTURES")
IMAGES = range(0, 100, 5)          # 20 images par jeu

# --- reglages du script local_MAD_CCL (reglages de reference) ---
LAMBDA_MILIEU = 660e-9 / 1.33
GRANDISSEMENT, PIX, NPIX = 40.0, 7e-6, 1024
DX = PIX / GRANDISSEMENT
DZ, NB_PLANS = 0.5e-6, 240
PASSE_HAUT, PASSE_BAS = 15, 0
FOCUS, SUM_SIZE = Focus_type.SUM_OF_VARIANCE, 9
K = 25.0
MAILLE_XY, MAILLE_Z, PAS_Z, PAS_XY = 64, 25, 5, 4
CHAMP_UM, MARGE_UM = NPIX * DX * 1e6, 10.0

# --- tampons GPU, comme dans le script ---
d_fft_holo = cp.zeros((NPIX, NPIX), dtype=cp.complex64)
d_fft_holo_filtered = cp.zeros((NPIX, NPIX), dtype=cp.complex64)
d_fft_holo_propag = cp.zeros((NPIX, NPIX), dtype=cp.complex64)
d_holo_filtered = cp.zeros((NPIX, NPIX), dtype=cp.float32)
d_holo_propag = cp.zeros((NPIX, NPIX), dtype=cp.complex64)
d_KERNEL = cp.zeros((NPIX, NPIX), dtype=cp.complex64)
d_volume = cp.zeros((NB_PLANS, NPIX, NPIX), dtype=cp.float32)
d_bin = cp.zeros((NB_PLANS, NPIX, NPIX), dtype=cp.bool_)


def objets_detectes(h_holo, distance_ini):
    """Pipeline local_MAD_CCL sur un hologramme deja divise par la moyenne du film.
    Renvoie un DataFrame (x, y, z en m, voxels, pic, fond, sigma, niveau) et le fond des mailles."""
    propag.volume_propag_angular_spectrum_to_module(
        cp.asarray(h_holo), d_fft_holo, d_fft_holo_filtered, d_KERNEL, d_holo_filtered, d_fft_holo_propag,
        d_holo_propag, d_volume, LAMBDA_MILIEU, GRANDISSEMENT, PIX, NPIX, NPIX, distance_ini, DZ, NB_PLANS,
        PASSE_HAUT, PASSE_BAS)
    focus.focus(d_volume, d_volume, SUM_SIZE, FOCUS)
    infos = mailles_fond_mad(d_volume, K, MAILLE_XY, MAILLE_Z, PAS_Z, PAS_XY)
    d_seuil, _ = calc_threshold_local(d_volume, K, MAILLE_XY, MAILLE_Z, infos=infos)
    d_labels, n = CCL3D(d_bin, d_volume, type_threshold.THRESHOLD, d_seuil, 26)
    del d_seuil
    cp.get_default_memory_pool().free_all_blocks()
    features = CCA_CUDA_float(d_labels, d_volume, n, 0, NPIX, NPIX, NB_PLANS, DX, DX, DZ, z_offset=distance_ini)
    # pic du focus de chaque composante (etiquettes 1..n, la ligne i de features est l'etiquette i + 1)
    d_pic = cp.zeros(n + 1, dtype=cp.float32)
    cupyx.scatter_max(d_pic, d_labels.ravel(), d_volume.ravel())
    pic = cp.asnumpy(d_pic)[1:]
    del d_labels, d_pic
    cp.get_default_memory_pool().free_all_blocks()

    fond, sigma = cp.asnumpy(infos["fond"]), cp.asnumpy(infos["sigma"])
    # barycentre en voxels -> coordonnees de la grille des mailles (valeurs au centre des mailles)
    vx = features[:, 1] / DX
    vy = features[:, 2] / DX
    vz = (features[:, 3] - distance_ini) / DZ
    grille = np.stack([(vz + 0.5) / MAILLE_Z - 0.5, (vy + 0.5) / MAILLE_XY - 0.5, (vx + 0.5) / MAILLE_XY - 0.5])
    f = map_coordinates(fond, grille, order=1, mode="nearest")
    s = map_coordinates(sigma, grille, order=1, mode="nearest")
    d = pd.DataFrame({"x_m": features[:, 1], "y_m": features[:, 2], "z_m": features[:, 3],
                      "voxels": features[:, 4].astype(int), "pic": pic, "fond": f, "sigma": s,
                      "niveau": (pic - f) / s})
    return d, fond, sigma


def interieur(x_m, y_m):
    x, y = x_m * 1e6, y_m * 1e6
    return np.minimum.reduce([x, CHAMP_UM - x, y, CHAMP_UM - y]) >= MARGE_UM


def residu(chemins):
    """Ecart-type spatial de I(t) / moyenne_t(I) - 1, moyenne sur les images."""
    pile = np.stack([read_image(c).astype(np.float32) for c in chemins])
    moyenne = pile.mean(axis=0)
    return float(np.mean([np.std(p / moyenne - 1) for p in pile]))


def main():
    lignes, resume = [], []
    for nom, dossier, distance_ini, simule in JEUX:
        chemins = lister_images(dossier, "bmp")
        if simule:
            chemins = [c for c in chemins if os.path.basename(c).startswith("holo_")]
        moyenne, _, _ = calc_holo_moyen(chemins, type_moyenne="arithmetique", taille=(NPIX, NPIX))
        verite = pd.read_csv(os.path.join(dossier, "verite_terrain.csv")) if simule else None
        fonds_mailles, sigmas_mailles = [], []
        for i in IMAGES:
            h = read_image(chemins[i], NPIX, NPIX) / moyenne
            d, fond, sigma = objets_detectes(h, distance_ini)
            fonds_mailles.append(fond.ravel())
            sigmas_mailles.append(sigma.ravel())
            d = d[interieur(d.x_m, d.y_m)].copy()
            d["apparie"] = np.nan
            if simule:
                v = verite[verite["HOLOGRAM NUMBER"] == i + 1]
                v = v[interieur(v["X POSITION (m)"], v["Y POSITION (m)"])]
                vrai = v[["X POSITION (m)", "Y POSITION (m)", "Z POSITION (m)"]].to_numpy(float)
                _, j_det = banc.apparie_indices(d[["x_m", "y_m", "z_m"]].to_numpy(float), vrai)
                d["apparie"] = False
                d.iloc[j_det, d.columns.get_loc("apparie")] = True
                d["bacteries_vraies"] = len(v)
            d.insert(0, "image", i)
            d.insert(0, "jeu", nom)
            lignes.append(d)
            print("{} image {:>2}: {:>3} objets, niveau median {:.0f}".format(nom, i, len(d), d.niveau.median()),
                  flush=True)
        tout = pd.concat([x for x in lignes if x.jeu.iloc[0] == nom])
        q = np.percentile(tout.niveau, [10, 25, 50, 75, 90])
        ligne = dict(jeu=nom, images=len(IMAGES), objets_par_image=len(tout) / len(IMAGES),
                     niveau_p10=q[0], niveau_p25=q[1], niveau_median=q[2], niveau_p75=q[3], niveau_p90=q[4],
                     voxels_median=float(tout.voxels.median()),
                     fond_mailles_median=float(np.median(np.concatenate(fonds_mailles))),
                     sigma_mailles_median=float(np.median(np.concatenate(sigmas_mailles))),
                     residu_hologramme=residu(chemins))
        if simule:
            ap = tout[tout.apparie.astype(bool)]
            ligne.update(bacteries_vraies_par_image=float(tout.groupby("image").bacteries_vraies.first().mean()),
                         apparies_par_image=len(ap) / len(IMAGES),
                         non_apparies_par_image=(len(tout) - len(ap)) / len(IMAGES),
                         niveau_median_apparies=float(ap.niveau.median()))
        resume.append(ligne)

    # le fond seul: ce qu'il laisse apres division par la moyenne du film
    for source in sorted(os.listdir(FONDS)):
        if os.path.isdir(os.path.join(FONDS, source)):
            resume.append(dict(jeu="fonds_" + source,
                               residu_hologramme=residu(lister_images(os.path.join(FONDS, source), "bmp"))))

    objets = pd.concat(lignes)
    objets.to_csv(os.path.join(ICI, "niveaux_objets.csv"), index=False)
    resume = pd.DataFrame(resume)
    resume.to_csv(os.path.join(ICI, "niveaux_resume.csv"), index=False)
    pd.set_option("display.width", 250)
    print(resume.round(4).T.to_string())

    # figure: distribution cumulee du niveau, et des voxels par objet
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for i, (nom, _, _, simule) in enumerate(JEUX):
        d = objets[objets.jeu == nom]
        st = style_serie(i)
        for ax, col in zip(axes, ("niveau", "voxels")):
            x = np.sort(d[col].to_numpy())
            ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=st["color"], linestyle=st["linestyle"],
                    marker=st["marker"], markevery=max(1, len(x) // 8), label=nom)
    axes[0].axvline(K, color="grey", lw=0.8)
    axes[0].set_xlabel("niveau = (pic - fond) / sigma de la maille  (K = 25 : seuil)")
    axes[1].set_xlabel("voxels par objet")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_ylabel("part cumulee des objets")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Objets detectes (SUM_OF_VARIANCE, sum_size 9, local MAD K 25), 20 images par jeu")
    fig.tight_layout()
    fig.savefig(os.path.join(ICI, "niveaux_bacteries.png"), dpi=130)


if __name__ == "__main__":
    main()
