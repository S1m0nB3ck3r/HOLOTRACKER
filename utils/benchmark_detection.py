# -*- coding: utf-8 -*-

"""
Filename: benchmark_detection.py

Description:
Rappel et precision des methodes de detection, sur les hologrammes simules de
'HOLOGRAM_DATA/SIMULATION/BACTERIA/', dont la verite terrain est connue.

    seuil global + CCL3D   -> script_localisation_pipeline_global_CCL.py
    seuil local + maxima   -> script_localisation_pipeline_local_sigma_maxima.py

Les methodes partagent le meme volume de focus: il est calcule une fois par hologramme, seule
l'etape de detection change. Les parametres ci-dessous recopient ceux des scripts; les
modifier ici ne change rien aux scripts, et reciproquement.

Les simulations viennent du simulateur GUI du projet Simu-Bacteria-Holograms. Un dossier
par densite, N10/ ou N10/<date>/ (horodate, sortie brute du GUI ; le plus recent est pris),
qui contient:

    parameters_simu_bact.json          les parametres de la simulation
    simulated_hologram/holo_<n>.bmp    l'hologramme n, 8 bits (le simulateur etire chaque
                                       image sur 0-255; les .npy flottants ont ete supprimes
                                       le 2026-12-15 pour que les donnees tiennent dans git)
    object_positions/bact_<n>.csv      ses objets: x_position_m, y_position_m, z_position_m...

Conventions de lecture, verifiees a chaque execution par le biais de position affiche:

  - X est l'axe horizontal de l'image (colonnes), Y l'axe vertical (lignes, vers le bas),
    dans HOLOTRACKER comme dans le simulateur depuis le 2026-11-27: x_position_m se lit
    directement comme notre X, y_position_m comme notre Y. Les simulations plus anciennes
    avaient X et Y echanges et ne doivent plus etre utilisees ;
  - z_position_m est compte depuis le premier plan du volume simule, alors que nos
    scripts reconstruisent depuis la camera: il faut ajouter distance_volume_camera ;
  - l'illumination simulee est uniforme et il n'y a pas d'hologramme de reference:
    l'hologramme se nettoie en le divisant par sa propre moyenne. L'etirement 0-255 du .bmp
    (un gain et un decalage par image) ne change pas la detection: le passe-haut retire le
    decalage, et le seuil comme les barycentres ignorent le gain. Mesure sur les 200
    hologrammes de BACTERIA et SPHERE_PSP, .bmp contre .npy: voir archive/2026-12-15_130555/DESCRIPTION.md.

Un objet est considere retrouve si une detection est a moins de 3 um en XY et 5 um en Z,
comme dans les mesures du projet Simu-Bacteria-Holograms.

Usage:
    python utils/benchmark_detection.py
    python utils/benchmark_detection.py "HOLOGRAM_DATA/SIMULATION/BACTERIA"

Author: Simon BECKER
mail: simon.becker@univ-lorraine.fr

License: GNU General Public License v3.0
"""

import glob
import json
import os
import sys

import numpy as np
from PIL import Image

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RACINE, "code_locate"))

import cupy as cp
import pandas as pd

import focus
import propagation as propag
from focus import Focus_type
from CCL3D import (CCA_CUDA_float, CCL3D, calc_threshold, calc_threshold_local,
                   mailles_fond_median, mailles_fond_sigma,
                   maxima_centroides, taille_boite_voxels, type_threshold)

# --- parametres, recopies des deux scripts hors interface -------------------------------
NB_PIX_X = NB_PIX_Y = 1024
NB_PLANE = 240
PIX_SIZE = 7e-6
MAGNIFICATION = 40.0
WAVELENGTH = 660e-9
INDEX_MEDIUM = 1.33
DX = DY = PIX_SIZE / MAGNIFICATION
DZ = 0.5e-6
DISTANCE_INI = 0.0
FILTRE = (15, 125)
TYPE_FOCUS = Focus_type.SUM_OF_VARIANCE
SUM_SIZE = 15

K_GLOBAL = 11.0                 # script_localisation_pipeline_global_CCL.py en porte 15
CONNECTIVITE = 26
MIN_VOXEL = 0                   # 0 = pas de filtre sur la taille

K_LOCAL_CCL = 20.0              # script_localisation_pipeline_local_sigma_CCL.py
K_MEDIANE = 6.0                 # seuil = fond median x (1 + K); autre echelle que les K ci-dessus
K_MAXIMA = 15.0                 # script_localisation_pipeline_local_sigma_maxima.py en porte 20
MAILLE_XY, MAILLE_Z = 64, 25
KAPPA, NB_PASSES, PERCENTILE = 3.0, 3, 10
PAS_ECHANTILLON = 1
BOITE_XY, BOITE_Z = 2.1e-6, 5.3e-6

# Les trois methodes comparees, dans l'ordre d'affichage. Elles partagent le meme volume de
# focus: il est calcule une fois par hologramme, seule l'etape de detection change.
METHODES = ("global + CCL", "local + CCL", "local mediane + CCL", "local + maxima")

# --- tolerances d'appariement -----------------------------------------------------------
TOL_XY, TOL_Z = 3e-6, 5e-6
ANGLE_COUCHEE = 60.0            # phi au-dela duquel la bacterie est dite couchee


def est_film(dossier):
    """Vrai si le dossier est un film simule (holo_000.bmp ... et verite_terrain.csv, format de
    Simu-Bacteria-Holograms/SIMU_FILM_REF, par exemple SIMU FILM STATISTIQUE/SIMU_STAT_N050)."""
    return os.path.exists(os.path.join(dossier, "verite_terrain.csv"))


def est_simulation(dossier):
    """Vrai si le dossier contient directement une simulation (simulated_hologram/) ou un film."""
    return os.path.isdir(os.path.join(dossier, "simulated_hologram")) or est_film(dossier)


def numero_densite(dossier):
    """N d'un dossier de densite: N10 -> 10, SIMU_STAT_N050 -> 50."""
    return int(os.path.basename(os.path.normpath(dossier)).rsplit("N", 1)[1])


def dossiers_simulation(racine_holo):
    """Un dossier de simulation par densite, par N croissant: N10/ (ou SIMU_STAT_N050/) lui-meme
    s'il contient la simulation (N10/simulated_hologram/...), sinon son sous-dossier horodate le
    plus recent qui en contient une (N10/<date>/simulated_hologram/...)."""
    dossiers = []
    candidats = [d for d in glob.glob(os.path.join(racine_holo, "*N[0-9]*")) if os.path.isdir(d)]
    for dossier_densite in sorted(candidats, key=numero_densite):
        if est_simulation(dossier_densite):
            dossiers.append(dossier_densite)
            continue
        sous = sorted(d for d in glob.glob(os.path.join(dossier_densite, "*"))
                      if est_simulation(d))
        if sous:
            dossiers.append(sous[-1])          # la simulation la plus recente
    return dossiers


def numeros_hologrammes(dossier):
    """Numeros n des hologrammes simulated_hologram/holo_<n>.bmp d'un dossier (holo_<nnn>.bmp
    pour un film), dans l'ordre."""
    if est_film(dossier):
        chemins = glob.glob(os.path.join(dossier, "holo_*.bmp"))
    else:
        chemins = glob.glob(os.path.join(dossier, "simulated_hologram", "holo_*.bmp"))
    return sorted(int(os.path.basename(c)[len("holo_"):-len(".bmp")]) for c in chemins)


def lire_simulation(dossier, n):
    """Hologramme n nettoye, positions vraies (metres, repere HOLOTRACKER) et angle phi.

    Lit indifferemment une simulation de bacteries (parameters_simu_bact.json, bact_<n>.csv)
    ou de spheres (parameters_simu_sphere.json, sphere_<n>.csv). Une sphere n'a pas
    d'orientation: son angle phi vaut NaN.

    Refuse une simulation dont l'optique differe de celle des parametres ci-dessus: les
    positions reconstruites n'y seraient pas comparables aux positions vraies.
    """
    if est_film(dossier):
        return lire_film(dossier, n)
    spheres = os.path.exists(os.path.join(dossier, "parameters_simu_sphere.json"))
    objet = "sphere" if spheres else "bact"
    p = json.load(open(os.path.join(dossier, "parameters_simu_{}.json".format(objet))))
    for cle, attendu in (("pix_size", PIX_SIZE), ("grossissement", MAGNIFICATION),
                         ("wavelength", WAVELENGTH), ("index_milieu", INDEX_MEDIUM),
                         ("holo_size_xy", NB_PIX_X)):
        if not np.isclose(float(p[cle]), attendu, rtol=1e-6):
            raise ValueError("{} : {} = {} dans la simulation, {} ici".format(
                dossier, cle, p[cle], attendu))

    h = Image.open(os.path.join(dossier, "simulated_hologram", "holo_{}.bmp".format(n)))
    h = np.asarray(h, dtype=np.float32)
    h_net = h / h.mean()                       # illumination uniforme, pas de holo_ref

    v = pd.read_csv(os.path.join(dossier, "object_positions", "{}_{}.csv".format(objet, n)))
    positions = np.stack([v["x_position_m"].to_numpy(),            # X : colonnes
                          v["y_position_m"].to_numpy(),            # Y : lignes
                          v["z_position_m"].to_numpy() + float(p["distance_volume_camera"])],
                         axis=1)
    phi = np.full(len(v), np.nan) if spheres else v["phi_angle"].to_numpy()
    return h_net, positions, phi


def lire_film(dossier, n):
    """Comme lire_simulation, pour une image d'un film simule: holo_<nnn>.bmp et ses lignes
    de verite_terrain.csv (HOLOGRAM NUMBER = n + 1, positions en metres, Z = distance au
    capteur, distance volume-camera comprise; PHI = angle a l'axe optique)."""
    p = json.load(open(os.path.join(dossier, "parametres.json"), encoding="utf-8"))["optique"]
    for cle, attendu in (("pixel_m", PIX_SIZE), ("grossissement", MAGNIFICATION),
                         ("longueur_onde_m", WAVELENGTH), ("indice_milieu", INDEX_MEDIUM),
                         ("nb_pix", NB_PIX_X)):
        if not np.isclose(float(p[cle]), attendu, rtol=1e-6):
            raise ValueError("{} : {} = {} dans la simulation, {} ici".format(
                dossier, cle, p[cle], attendu))

    h = Image.open(os.path.join(dossier, "holo_{:03d}.bmp".format(n)))
    h = np.asarray(h, dtype=np.float32)
    h_net = h / h.mean()                       # illumination uniforme, pas de holo_ref

    v = pd.read_csv(os.path.join(dossier, "verite_terrain.csv"))
    v = v[v["HOLOGRAM NUMBER"] == n + 1]
    positions = v[["X POSITION (m)", "Y POSITION (m)", "Z POSITION (m)"]].to_numpy(float)
    return h_net, positions, v["PHI (deg)"].to_numpy(float)


def apparie_indices(detections, vrai):
    """Appariement glouton au plus proche, sous les tolerances.

    Rend deux tableaux d'entiers de meme longueur (i_vrai, j_detection): l'objet vrai
    i_vrai[k] est apparie a la detection j_detection[k]. Un objet vrai et une detection ne
    peuvent servir qu'une fois.
    """
    i_vrai, j_det = [], []
    if len(detections) == 0 or len(vrai) == 0:
        return np.array(i_vrai, dtype=int), np.array(j_det, dtype=int)

    dxy = np.hypot(vrai[:, None, 0] - detections[None, :, 0],
                   vrai[:, None, 1] - detections[None, :, 1])
    dz = np.abs(vrai[:, None, 2] - detections[None, :, 2])
    cout = np.where((dxy <= TOL_XY) & (dz <= TOL_Z), dxy + dz, np.inf)

    for _ in range(min(len(vrai), len(detections))):
        i, j = np.unravel_index(np.argmin(cout), cout.shape)
        if not np.isfinite(cout[i, j]):
            break
        i_vrai.append(i)
        j_det.append(j)
        cout[i, :] = np.inf
        cout[:, j] = np.inf
    return np.array(i_vrai, dtype=int), np.array(j_det, dtype=int)


def apparie(detections, vrai):
    """Comme apparie_indices, sous une autre forme.

    Rend (trouve, nb_detections_appariees, ecarts) ou trouve[i] dit si l'objet vrai i a ete
    retrouve et ecarts[k] = detection - verite pour chaque paire.
    """
    i_vrai, j_det = apparie_indices(detections, vrai)
    trouve = np.zeros(len(vrai), dtype=bool)
    trouve[i_vrai] = True
    ecarts = detections[j_det] - vrai[i_vrai] if len(i_vrai) else np.zeros((0, 3))
    return trouve, len(i_vrai), ecarts


def scores(detections, vrai, phi):
    trouve, n_appariees, ecarts = apparie(detections, vrai)
    couchees = phi > ANGLE_COUCHEE
    return {
        "rappel": trouve.mean() if len(vrai) else np.nan,
        "precision": n_appariees / len(detections) if len(detections) else np.nan,
        "rappel_couchees": trouve[couchees].mean() if couchees.any() else np.nan,
        "nb_detections": len(detections),
        "ecarts": ecarts,
    }


def main(racine_holo):
    if not os.path.isdir(racine_holo):
        print("repertoire introuvable: {}".format(racine_holo))
        return 1

    bufs = [cp.zeros((NB_PIX_Y, NB_PIX_X), dtype=t) for t in
            (cp.complex64, cp.complex64, cp.complex64, cp.float32, cp.complex64, cp.complex64)]
    d_volume = cp.zeros((NB_PLANE, NB_PIX_Y, NB_PIX_X), dtype=cp.float32)
    d_binaire = cp.zeros((NB_PLANE, NB_PIX_Y, NB_PIX_X), dtype=cp.bool_)
    boite = taille_boite_voxels(BOITE_XY, BOITE_Z, DX, DZ)

    print("Banc d'essai detection, {} plans de {:.1f} um depuis {:.1f} um, filtre {}-{},"
          " {} sum_size {}".format(NB_PLANE, DZ * 1e6, DISTANCE_INI * 1e6, FILTRE[0],
                                   FILTRE[1], TYPE_FOCUS.name, SUM_SIZE))
    print("boite des maxima: {} plans x {} x {} px\n".format(*boite))
    print("{:>5} {:>6} {:<22} {:>7} {:>10} {:>9} {:>9}".format(
        "N", "holos", "methode", "rappel", "precision", "couchees", "detect."))

    resultats = []
    for dossier in dossiers_simulation(racine_holo):
        holos = numeros_hologrammes(dossier)

        acc = {nom: [] for nom in METHODES}
        ecarts = {nom: [] for nom in METHODES}
        for n in holos:
            h_net, vrai, phi = lire_simulation(dossier, n)
            propag.volume_propag_angular_spectrum_to_module(
                cp.asarray(h_net), *bufs, d_volume,
                WAVELENGTH / INDEX_MEDIUM, MAGNIFICATION, PIX_SIZE, NB_PIX_X, NB_PIX_Y,
                DISTANCE_INI, DZ, NB_PLANE, *FILTRE)
            focus.focus(d_volume, d_volume, SUM_SIZE, TYPE_FOCUS)

            # seuil global + composantes connexes
            seuil = calc_threshold(d_volume, K_GLOBAL)
            d_labels, nb = CCL3D(d_binaire, d_volume, type_threshold.THRESHOLD, seuil,
                                 CONNECTIVITE)
            f_ccl = CCA_CUDA_float(d_labels, d_volume, nb, 1, NB_PIX_X, NB_PIX_Y, NB_PLANE,
                                   DX, DY, DZ, z_offset=DISTANCE_INI)
            del d_labels
            cp.get_default_memory_pool().free_all_blocks()
            if MIN_VOXEL > 0 and len(f_ccl):
                f_ccl = f_ccl[f_ccl[:, 4] >= MIN_VOXEL]

            # seuil local + composantes connexes
            d_seuil, _ = calc_threshold_local(d_volume, K_LOCAL_CCL, MAILLE_XY, MAILLE_Z,
                                              KAPPA, NB_PASSES, PERCENTILE, PAS_ECHANTILLON)
            d_labels, nb = CCL3D(d_binaire, d_volume, type_threshold.THRESHOLD, d_seuil,
                                 CONNECTIVITE)
            del d_seuil
            cp.get_default_memory_pool().free_all_blocks()
            f_local = CCA_CUDA_float(d_labels, d_volume, nb, 1, NB_PIX_X, NB_PIX_Y, NB_PLANE,
                                     DX, DY, DZ, z_offset=DISTANCE_INI)
            del d_labels
            cp.get_default_memory_pool().free_all_blocks()
            if MIN_VOXEL > 0 and len(f_local):
                f_local = f_local[f_local[:, 4] >= MIN_VOXEL]

            # seuil local par mediane + composantes connexes
            infos_med = mailles_fond_median(d_volume, K_MEDIANE, MAILLE_XY, MAILLE_Z)
            d_seuil, _ = calc_threshold_local(d_volume, K_MEDIANE, MAILLE_XY, MAILLE_Z,
                                              infos=infos_med)
            d_labels, nb = CCL3D(d_binaire, d_volume, type_threshold.THRESHOLD, d_seuil,
                                 CONNECTIVITE)
            del d_seuil
            cp.get_default_memory_pool().free_all_blocks()
            f_med = CCA_CUDA_float(d_labels, d_volume, nb, 1, NB_PIX_X, NB_PIX_Y, NB_PLANE,
                                   DX, DY, DZ, z_offset=DISTANCE_INI)
            del d_labels
            cp.get_default_memory_pool().free_all_blocks()

            # seuil local + maxima
            infos = mailles_fond_sigma(d_volume, K_MAXIMA, MAILLE_XY, MAILLE_Z,
                                       KAPPA, NB_PASSES, PERCENTILE, PAS_ECHANTILLON)
            f_max, _ = maxima_centroides(d_volume, infos, boite, DX, DY, DZ,
                                         z_offset=DISTANCE_INI, capacite=400000)
            cp.get_default_memory_pool().free_all_blocks()

            for nom, f in zip(METHODES, (f_ccl, f_local, f_med, f_max)):
                s = scores(f[:, 1:4] if len(f) else np.zeros((0, 3)), vrai, phi)
                acc[nom].append((s["rappel"], s["precision"], s["rappel_couchees"],
                                 s["nb_detections"]))
                ecarts[nom].append(s["ecarts"])

        n_vrai = len(vrai)
        for nom in METHODES:
            a = np.array(acc[nom], dtype=float)
            moy = np.nanmean(a, axis=0)
            print("{:>5} {:>6} {:<22} {:>7.2f} {:>10.2f} {:>9.2f} {:>9.0f}".format(
                n_vrai, len(holos), nom, moy[0], moy[1], moy[2], moy[3]))
            e = np.vstack([x for x in ecarts[nom] if len(x)])
            resultats.append((n_vrai, nom, moy, e))
        print()

    print("Erreur de position des objets retrouves (biais +/- ecart-type, en um)")
    print("{:>5} {:<22} {:>16} {:>16} {:>16}".format("N", "methode", "X", "Y", "Z"))
    for n_vrai, nom, _, e in resultats:
        print("{:>5} {:<22} {:>+8.3f} +/-{:5.3f} {:>+8.3f} +/-{:5.3f} {:>+8.3f} +/-{:5.3f}".format(
            n_vrai, nom, e[:, 0].mean() * 1e6, e[:, 0].std() * 1e6,
            e[:, 1].mean() * 1e6, e[:, 1].std() * 1e6,
            e[:, 2].mean() * 1e6, e[:, 2].std() * 1e6))
    print("\nUn biais superieur a la tolerance signalerait une convention mal appliquee.")
    return 0


if __name__ == "__main__":
    chemin = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RACINE, "HOLOGRAM_DATA", "SIMULATION", "BACTERIA")
    sys.exit(main(chemin))
