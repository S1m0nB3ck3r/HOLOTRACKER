# -*- coding: utf-8 -*-

"""
Filename: benchmark.py

Description:
Le benchmark de detection de l'article: precision, rappel, F1 et erreurs de position du
pipeline HOLOTRACKER Locate, sur les hologrammes simules de 'HOLOGRAM_DATA/SIMULATION/BACTERIA/' (simulateur
multislice du projet Simu-Bacteria-Holograms, verite terrain connue), pour N = 10 a 500
bacteries par hologramme, 10 hologrammes par densite.

Reglages de reference de l'article (voir Publication/PLAN_REVISION.md):
    pixel camera 7 um, grossissement 40 (lus dans la simulation et verifies)
    filtre spectral passe-haut seul, rayon 15 pixels (pas de passe-bas)
    critere de focus SUM_OF_VARIANCE, fenetre sum_size = 11 pixels
    CCL3D en connexite 26, puis barycentre pondere de chaque composante

Quatre types de seuil sont compares, chacun avec son K optimise pour chaque densite:

    global sigma   moyenne + K x ecart-type du volume entier       (calc_threshold, GUI "global")
    local sigma    fond ecrete + K x max(sigma, plancher), par maille   (mailles_fond_sigma)
    global MAD     mediane + K x 1,4826 x MAD du volume entier     (seuil_global_mad, ci-dessous)
    local MAD      mediane + K x 1,4826 x MAD, par maille           (mailles_fond_mad, GUI "local MAD")

Le global MAD n'est pas propose par le logiciel: c'est un point de comparaison, qui separe
l'effet de l'estimateur robuste (mediane, MAD) de celui du decoupage en mailles.

Le facteur 1,4826 ramene le MAD a l'echelle d'un ecart-type pour un bruit gaussien: les
quatre K comptent donc des "ecarts-types" et se comparent directement. Les seuils locaux sont
calcules par mailles de 25 plans sur 64 x 64 pixels, sans recouvrement, puis interpoles en
trilineaire a tout le volume (calc_threshold_local), exactement comme dans core.py.

Pour chaque hologramme:
  1. lecture par benchmark_detection.lire_simulation: hologramme divise par sa moyenne,
     positions vraies dans le repere HOLOTRACKER (X colonnes, Y lignes, Z depuis le capteur);
  2. volume de module par spectre angulaire, puis volume de focus, en place comme le GUI;
  3. les statistiques de chaque seuil, une seule fois: elles ne dependent pas de K;
  4. pour chaque type de seuil et chaque K: seuil, CCL3D, barycentres, appariement a la
     verite (benchmark_detection.apparie_indices: glouton au plus proche, 3 um en XY, 5 um
     en Z).

Les bords de l'image sont exclus des scores. La reconstruction ne fait pas de zero padding:
pres du bord, la figure de diffraction d'un objet est tronquee et celle des objets du bord
oppose s'y replie (la FFT est periodique), et le rappel y baisse. On ne compte donc que la
zone a plus de MARGE_BORD (10 um, --marge-bord) des quatre bords:
  - rappel: sur les objets vrais de cette zone;
  - vrais positifs: les paires dont l'objet vrai est dans la zone;
  - faux positifs: les detections non appariees situees dans la zone.
L'appariement, lui, se fait sur tous les objets: une detection du bord qui correspond a un
objet vrai juste hors zone n'est ni bonne ni fausse, elle est ignoree. Le rappel selon la
distance au bord, lui, porte sur tous les objets: c'est ce graphe qui justifie la marge.

Pour chaque objet vrai, on note aussi son orientation phi (angle a l'axe optique), la distance
a son plus proche voisin et la distance au bord de l'image. Cela donne, au K optimal:
  - le rappel des bacteries couchees (phi > 60 deg) et debout (phi < 30 deg);
  - le rappel selon la distance au plus proche voisin (les objets proches se confondent);
  - le rappel selon la distance au bord, sur tous les objets, marge comprise: il montre
    jusqu'ou les objets proches du bord en patissent.

Les parametres du pipeline se changent en ligne de commande, pour l'etude de sensibilite;
chaque jeu de parametres ecrit dans son propre sous-repertoire:
    resultats_ss<sum_size>_hp<rayon>_m<maille_xy>x<maille_z>[_zp<bord>][_<seuils>][_K<K>][_<jeu>]/

    --passe-haut 0     aucun filtre spectral
    --zero-padding P   l'hologramme est complete de P pixels de zeros de chaque cote avant la
                       propagation (voir volume_module_zero_padding), puis chaque plan est
                       recadre sur le champ du capteur. HOLOTRACKER n'en fait pas: ce test dit
                       si cela changerait la detection pres des bords.
    --passe-bas R      ajoute un filtre passe-bas de rayon R pixels de Fourier (defaut 0: aucun;
                       NA = R x lambda / (1024 x 0,175 um), NA 0,9 <-> R = 244)
    --hologrammes H    ne mesure que les H premiers hologrammes de chaque densite
    --z-debut Z        premier plan reconstruit a Z um du capteur (defaut 0), par exemple 30
                       pour les films SIMU FILM STATISTIQUE (bacteries de 33 a 137 um)
    --marge-bord M     largeur en um de la bande exclue le long des bords (defaut 10)
    --seuils ...       ne balayer que certains types de seuil
    --focus NOM        un autre critere de focus que SUM_OF_VARIANCE (celui du GUI), pour
                       comparer les criteres chacun a son meilleur K
    --K K              un seul K au lieu du balayage; on garde alors l'erreur de chaque
                       detection appariee (erreurs.csv) et on trace son histogramme
    --simu DOSSIER     un autre jeu que BACTERIA, par exemple les billes de polystyrene
                       SPHERE_PSP: le nom du jeu s'ajoute au sous-repertoire. Une sphere n'a
                       pas d'orientation, le graphe couchees / debout est alors omis. Les
                       films simules (holo_000.bmp ..., verite_terrain.csv, dossiers
                       SIMU_STAT_N050 ...) se lisent aussi: N est celui du nom du dossier.

Sorties, dans ce sous-repertoire:
    objets.csv                      une ligne par objet vrai: phi, plus proche voisin, bord
    balayage_K.csv                  une ligne par (hologramme, type de seuil, K), avec la
                                    chaine 'trouves' (un 0 ou 1 par objet vrai, dans l'ordre
                                    de objets.csv)
    K_optimal_par_densite.csv       une ligne par (type de seuil, densite), au K optimal
    K_unique.csv                    idem, au meilleur K unique toutes densites confondues
    temps.csv                       temps de chaque etape, par hologramme
    detection_vs_densite.png        precision, rappel, F1
    K_optimal_vs_densite.png        le K optimal selon la densite
    rappel_orientation.png          rappel des couchees et des debout
    erreur_XYZ_vs_densite.png       biais et ecart-type en X, Y, Z
    rappel_vs_plus_proche_voisin.png
    rappel_vs_distance_bord.png

Usage:
    python report_benchmark/benchmark.py
    python report_benchmark/benchmark.py --sum-size 9 --passe-haut 15
    python report_benchmark/benchmark.py --maille 32 25
    python report_benchmark/benchmark.py --zero-padding 512 --seuils "global sigma" "local MAD"
    python report_benchmark/benchmark.py --seuils "local MAD" --K 25
    python report_benchmark/benchmark.py --sum-size 11 --simu HOLOGRAM_DATA/SIMULATION/SPHERE_PSP
    python report_benchmark/benchmark.py --sans-mesure
        (refait l'analyse et les graphes a partir des CSV, sans GPU)

Author: Simon BECKER
mail: simon.becker@univ-lorraine.fr

License: GNU General Public License v3.0
"""

import argparse
import os
import sys
import time

import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
sys.path.insert(0, os.path.join(RACINE, "code_locate"))
sys.path.insert(0, os.path.join(RACINE, "utils"))

# Les reductions CuPy passent sinon par CUB, que nvcc doit compiler, et nvcc ne compile pas
# sur la machine de developpement (voir CLAUDE.md). A fixer avant l'import de cupy.
os.environ["CUPY_ACCELERATORS"] = ""

import cupy as cp
from cupyx.scipy.fft import fft2, fftshift, ifft2, ifftshift
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import focus
import propagation as propag
from focus import Focus_type
from CCL3D import (CCA_CUDA_float, CCL3D, calc_threshold_local, mailles_fond_mad,
                   mailles_fond_sigma, type_threshold)

import benchmark_detection as banc          # lecture, appariement, optique du banc
import style_figures as sf                  # traces et marqueurs lisibles en noir et blanc

# --- parametres fixes -------------------------------------------------------------------
SIMU = os.path.join(RACINE, "HOLOGRAM_DATA", "SIMULATION", "BACTERIA")

# optique et volume: ceux du banc d'essai, verifies contre parameters_simu_bact.json par
# banc.lire_simulation (pixel 7 um, x40, 660 nm, n = 1,33, 1024 x 1024 pixels).
# 240 plans de 0,5 um depuis le capteur: les objets simules sont entre 20 et 120 um.
NB_PIX = banc.NB_PIX_X
NB_PLANE, DZ, DISTANCE_INI = banc.NB_PLANE, banc.DZ, banc.DISTANCE_INI
DX = banc.DX
CHAMP = NB_PIX * DX                         # cote de l'image au plan objet (m)
FOCUS_DEFAUT = "SUM_OF_VARIANCE"            # celui du GUI
FOCUS_COMPARES = ("SUM_OF_VARIANCE", "SUM_OF_GRADIENT", "SUM_OF_INTENSITY", "TENEGRAD",
                  "SUM_OF_LAPLACIAN")
CONNECTIVITE = 26

# ecretage du seuil local sigma: valeurs des scripts hors interface
KAPPA, NB_PASSES, PERCENTILE_PLANCHER, PAS_ECHANTILLON = 3.0, 3, 10, 1
# sous-echantillonnage du seuil global MAD: le meme que mailles_fond_mad dans une maille
PAS_Z_MAD, PAS_XY_MAD = 5, 4

# K balayes, echelle log, la meme grille pour les quatre seuils (tous en "ecarts-types")
GRILLE_K = np.round(np.geomspace(2.5, 250.0, 19), 2)
SEUILS = ("global sigma", "local sigma", "global MAD", "local MAD")

# Au-dela de ce nombre de detections par objet vrai, la precision est sous 5 % et
# l'appariement glouton deviendrait tres long: le K est note sans appariement, F1 nul.
DETECTIONS_MAX_PAR_OBJET = 20
PHI_COUCHEE, PHI_DEBOUT = 60.0, 30.0    # couchee: phi > 60 deg ; debout: phi < 30 deg

# bande exclue des scores le long des quatre bords (um), voir l'en-tete
MARGE_BORD = 10.0

# classes de distance pour les graphes de rappel (um)
CLASSES_VOISIN = np.array([0, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 1000])
CLASSES_BORD = np.array([0, 2, 4, 6, 8, 10, 15, 20, 30, 50, 1000])

# densites montrees une a une dans les graphes de rappel selon une distance: au-dela de
# quatre courbes, on ne les distingue plus imprimees en noir et blanc
DENSITES_DETAIL = (10, 100, 300, 500)


def top():
    cp.cuda.Stream.null.synchronize()
    return time.perf_counter()


# --- la reconstruction avec zero padding, absente de HOLOTRACKER ------------------------
def volume_module_zero_padding(h_net, bord, passe_haut, d_volume):
    """Volume de module comme propag.volume_propag_angular_spectrum_to_module, avec zero padding.

    L'hologramme nettoye vaut 1 + contraste. On retire sa moyenne avant de le completer de
    'bord' pixels de zeros de chaque cote: le zero represente alors le fond, et le bord du
    capteur ne cree pas de marche. Le passe-haut retire de toute facon la composante continue,
    donc ce test se fait avec lui (passe_haut > 0).

    Le rayon du filtre est en pixels de Fourier: sur une grille n fois plus grande, la meme
    frequence de coupure tombe a un rayon n fois plus grand. On le multiplie donc par le
    rapport des tailles, pour couper exactement les memes periodes qu'en 1024.

    Le volume 2048 x 2048 x 240 ne tiendrait pas en memoire (4 Go): chaque plan est propage
    sur la grande grille, puis recadre sur le champ du capteur avant d'etre range.
    """
    if passe_haut <= 0:
        raise ValueError("le test de zero padding se fait avec le passe-haut")
    n = NB_PIX + 2 * bord
    d_holo = cp.zeros((n, n), dtype=cp.complex64)
    d_holo[bord:bord + NB_PIX, bord:bord + NB_PIX] = cp.asarray(h_net - h_net.mean())
    d_fft = fftshift(fft2(d_holo, norm="ortho"))
    rayon = passe_haut * n / NB_PIX
    propag.spec_filter_FFT(d_fft, d_fft, n, n, rayon, 0)

    d_kernel = cp.zeros((n, n), dtype=cp.complex64)
    nthread = 1024
    nblock = (n * n + nthread - 1) // nthread
    for i in range(NB_PLANE):
        distance = DISTANCE_INI + i * DZ
        propag.d_calc_kernel_angular_spectrum_jit[nblock, nthread](
            d_kernel, banc.WAVELENGTH / banc.INDEX_MEDIUM, banc.MAGNIFICATION, banc.PIX_SIZE,
            n, n, distance)
        plan = ifft2(ifftshift(d_fft * d_kernel), norm="ortho")
        d_volume[i] = cp.abs(plan[bord:bord + NB_PIX, bord:bord + NB_PIX])
    del d_holo, d_fft, d_kernel
    cp.get_default_memory_pool().free_all_blocks()


# --- le seul seuil absent de HOLOTRACKER ------------------------------------------------
def seuil_global_mad(d_focus):
    """Mediane et 1,4826 x MAD du volume entier: le seuil vaut mediane + K x sigma_MAD.

    C'est le seuil "local MAD" de mailles_fond_mad avec une seule maille, le volume. Le meme
    sous-echantillonnage (un plan sur 5, un pixel sur 4 en X et en Y) laisse 2,6 millions de
    voxels, largement assez pour deux medianes.
    """
    echantillon = d_focus[::PAS_Z_MAD, ::PAS_XY_MAD, ::PAS_XY_MAD].ravel()
    mediane = float(cp.percentile(echantillon, 50))
    mad = float(cp.percentile(cp.abs(echantillon - mediane), 50))
    return mediane, 1.4826 * mad


def statistiques(d_focus, maille_xy, maille_z, temps):
    """Ce dont chaque seuil a besoin, calcule une fois par hologramme (independant de K)."""
    stats = {}
    t0 = top()
    # calc_threshold refait moyenne et ecart-type a chaque appel; on les garde une fois
    stats["global sigma"] = (float(cp.mean(d_focus)), float(cp.std(d_focus)))
    t1 = top()
    stats["local sigma"] = mailles_fond_sigma(d_focus, 1.0, maille_xy, maille_z, KAPPA,
                                              NB_PASSES, PERCENTILE_PLANCHER,
                                              PAS_ECHANTILLON)
    t2 = top()
    stats["global MAD"] = seuil_global_mad(d_focus)
    t3 = top()
    stats["local MAD"] = mailles_fond_mad(d_focus, 1.0, maille_xy, maille_z)
    t4 = top()
    cp.get_default_memory_pool().free_all_blocks()
    for nom, debut, fin in (("statistiques global sigma", t0, t1),
                            ("statistiques local sigma", t1, t2),
                            ("statistiques global MAD", t2, t3),
                            ("statistiques local MAD", t3, t4)):
        temps.append(dict(etape=nom, ms=1000 * (fin - debut)))
    return stats


def seuil_pour(type_seuil, K, d_focus, stats, maille_xy, maille_z):
    """Le seuil passe a CCL3D: un flottant (global) ou un volume interpole (local)."""
    if type_seuil in ("global sigma", "global MAD"):
        centre, dispersion = stats[type_seuil]
        return centre + K * dispersion
    g = stats[type_seuil]
    infos = dict(g)
    if type_seuil == "local sigma":
        infos["seuil_mailles"] = g["fond"] + np.float32(K) * cp.maximum(
            g["sigma"], cp.float32(g["sigma_plancher"]))
    else:                                                       # local MAD
        infos["seuil_mailles"] = g["fond"] + np.float32(K) * g["sigma"]
    seuil, _ = calc_threshold_local(d_focus, K, maille_xy, maille_z, infos=infos)
    return seuil


def detecte(d_focus, d_binaire, seuil):
    """CCL3D + barycentres: positions (n, 3) en metres."""
    lab, nb = CCL3D(d_binaire, d_focus, type_threshold.THRESHOLD, seuil, CONNECTIVITE)
    if nb == 0:
        del lab
        cp.get_default_memory_pool().free_all_blocks()
        return np.zeros((0, 3))
    f = CCA_CUDA_float(lab, d_focus, nb, 1, NB_PIX, NB_PIX, NB_PLANE, DX, DX, DZ,
                       z_offset=DISTANCE_INI)
    del lab
    cp.get_default_memory_pool().free_all_blocks()
    return f[:, 1:4]


def distance_bord(positions):
    """Distance (m) de chaque position (n, 3) au plus proche des quatre bords de l'image."""
    x, y = positions[:, 0], positions[:, 1]
    return np.minimum.reduce([x, CHAMP - x, y, CHAMP - y])


def description_objets(vrai, phi, densite, n):
    """Une ligne par objet vrai: orientation, plus proche voisin et distance au bord (um)."""
    d = np.linalg.norm(vrai[:, None, :] - vrai[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    voisin = d.min(axis=1) if len(vrai) > 1 else np.full(len(vrai), np.inf)
    x, y = vrai[:, 0], vrai[:, 1]
    bord = distance_bord(vrai)
    return pd.DataFrame(dict(densite=densite, hologramme=n, objet=np.arange(len(vrai)),
                             phi=phi, x_um=x * 1e6, y_um=y * 1e6, z_um=vrai[:, 2] * 1e6,
                             plus_proche_voisin_um=voisin * 1e6, distance_bord_um=bord * 1e6))


def mesure(type_focus, sum_size, passe_haut, maille_xy, maille_z, zero_padding, seuils, grille,
            simu, marge, passe_bas=0, nb_hologrammes=None):
    bufs = [cp.zeros((NB_PIX, NB_PIX), dtype=t) for t in
            (cp.complex64,) * 3 + (cp.float32,) + (cp.complex64,) * 2]
    d_volume = cp.zeros((NB_PLANE, NB_PIX, NB_PIX), dtype=cp.float32)
    d_binaire = cp.zeros((NB_PLANE, NB_PIX, NB_PIX), dtype=cp.bool_)
    filtre = (passe_haut, passe_bas)        # passe-bas 0 = pas de passe-bas

    print("volume {} plans de {:.1f} um depuis {:.1f} um, pixel objet {:.4f} um, filtre {},"
          " zero padding {} px, {} sum_size {}, mailles {} x {} x {}, seuils {}, K {},"
          " marge au bord {} um".format(
              NB_PLANE, DZ * 1e6, DISTANCE_INI * 1e6, DX * 1e6, filtre, zero_padding,
              type_focus.name, sum_size, maille_z, maille_xy, maille_xy, list(seuils),
              list(grille), marge * 1e6), flush=True)
    objets, lignes, temps, erreurs = [], [], [], []
    for dossier in banc.dossiers_simulation(simu):
        for n in banc.numeros_hologrammes(dossier)[:nb_hologrammes]:   # None: tous
            h_net, vrai, phi = banc.lire_simulation(dossier, n)
            # densite: le N du dossier. Dans un film, le nombre d'objets vrais varie d'une
            # image a l'autre (bacteries qui entrent et sortent du champ): n_vrai
            densite = banc.numero_densite(dossier)
            n_vrai = len(vrai)
            objets.append(description_objets(vrai, phi, densite, n))
            interieur = distance_bord(vrai) >= marge       # objets vrais comptes
            couchee = (phi > PHI_COUCHEE) & interieur
            debout = (phi < PHI_DEBOUT) & interieur

            t0 = top()
            if zero_padding > 0:
                volume_module_zero_padding(h_net, zero_padding, passe_haut, d_volume)
            else:                           # comme HOLOTRACKER
                propag.volume_propag_angular_spectrum_to_module(
                    cp.asarray(h_net), *bufs, d_volume, banc.WAVELENGTH / banc.INDEX_MEDIUM,
                    banc.MAGNIFICATION, banc.PIX_SIZE, NB_PIX, NB_PIX, DISTANCE_INI, DZ,
                    NB_PLANE, *filtre)
            t1 = top()
            # en place, comme le GUI: le volume de module devient le volume de focus
            focus.focus(d_volume, d_volume, sum_size, type_focus)
            t2 = top()
            temps.append(dict(etape="propagation", ms=1000 * (t1 - t0)))
            temps.append(dict(etape="focus", ms=1000 * (t2 - t1)))
            maximum = float(cp.max(d_volume))
            stats = statistiques(d_volume, maille_xy, maille_z, temps)

            for type_seuil in seuils:
                for K in grille:
                    ligne = dict(densite=densite, hologramme=n, seuil=type_seuil, K=K,
                                 marge_bord_um=marge * 1e6,
                                 detections=0, detections_comptees=0, appariees=0,
                                 rappel=0.0, precision=np.nan,
                                 f1=0.0, couchees=int(couchee.sum()), couchees_trouvees=0,
                                 debout=int(debout.sum()), debout_trouvees=0,
                                 trouves="0" * n_vrai)
                    t0 = top()
                    seuil = seuil_pour(type_seuil, K, d_volume, stats, maille_xy, maille_z)
                    if not isinstance(seuil, cp.ndarray) and seuil >= maximum:
                        lignes.append(ligne)               # plus rien ne passe le seuil
                        continue
                    det = detecte(d_volume, d_binaire, seuil)
                    del seuil
                    temps.append(dict(etape="seuil + CCL + barycentres " + type_seuil,
                                      ms=1000 * (top() - t0)))
                    ligne["detections"] = len(det)
                    if len(det) > DETECTIONS_MAX_PAR_OBJET * n_vrai:
                        ligne.update(rappel=np.nan, couchees_trouvees=np.nan,
                                     debout_trouvees=np.nan, trouves="")  # non apparie
                    elif len(det):
                        i_vrai, j_det = banc.apparie_indices(det, vrai)
                        trouve = np.zeros(n_vrai, dtype=bool)
                        trouve[i_vrai] = True
                        appariee = np.zeros(len(det), dtype=bool)
                        appariee[j_det] = True
                        # on ne compte que la zone a plus de 'marge' des bords (voir l'en-tete)
                        comptee = interieur[i_vrai]            # paires d'un objet interieur
                        n_app = int(comptee.sum())
                        fausses = int((~appariee & (distance_bord(det) >= marge)).sum())
                        ecarts = det[j_det[comptee]] - vrai[i_vrai[comptee]]
                        r = trouve[interieur].mean()
                        p = n_app / (n_app + fausses) if n_app + fausses else np.nan
                        ligne.update(detections_comptees=n_app + fausses, appariees=n_app,
                                     rappel=r, precision=p,
                                     f1=2 * r * p / (r + p) if r + p > 0 else 0.0,
                                     couchees_trouvees=int(trouve[couchee].sum()),
                                     debout_trouvees=int(trouve[debout].sum()),
                                     trouves="".join("1" if t else "0" for t in trouve))
                        # sommes pour regrouper biais et ecart-type sur une densite
                        for axe, col in enumerate(("x", "y", "z")):
                            e = ecarts[:, axe] if n_app else np.zeros(0)
                            ligne["somme_e" + col] = float(e.sum())
                            ligne["somme_e2" + col] = float((e ** 2).sum())
                        # a K fixe, on garde aussi chaque erreur, pour les histogrammes
                        if len(grille) == 1:
                            for e in ecarts:
                                erreurs.append(dict(densite=densite, hologramme=n,
                                                    seuil=type_seuil, K=K, ex_um=e[0] * 1e6,
                                                    ey_um=e[1] * 1e6, ez_um=e[2] * 1e6))
                    lignes.append(ligne)
            del stats
            cp.get_default_memory_pool().free_all_blocks()
            print("   N = {} hologramme {} fait".format(densite, n), flush=True)
    return (pd.concat(objets, ignore_index=True), pd.DataFrame(lignes), pd.DataFrame(temps),
            pd.DataFrame(erreurs))


# --- analyse ----------------------------------------------------------------------------
def presents(df):
    """Les types de seuil mesures dans df, dans l'ordre de SEUILS."""
    mesures = set(df.seuil)
    return [s for s in SEUILS if s in mesures]


def regroupe(b):
    """Indicateurs d'un groupe d'hologrammes (une densite) a un K donne."""
    n_app = b.appariees.sum()
    ligne = dict(rappel=b.rappel.mean(), precision=b.precision.mean(), f1=b.f1.mean(),
                 detections_par_holo=b.detections.mean(), appariees=int(n_app),
                 rappel_couchees=b.couchees_trouvees.sum() / b.couchees.sum(),
                 rappel_debout=b.debout_trouvees.sum() / b.debout.sum())
    for col in ("x", "y", "z"):
        biais = b["somme_e" + col].sum() / n_app if n_app else np.nan
        ligne["biais_" + col] = biais
        ligne["ecart_type_" + col] = (np.sqrt(b["somme_e2" + col].sum() / n_app - biais ** 2)
                                      if n_app else np.nan)
    return ligne


def analyse(balayage):
    """K optimal par (seuil, densite), et meilleur K unique par seuil."""
    f1 = balayage.groupby(["seuil", "densite", "K"]).f1.mean().reset_index()
    par_densite, unique = [], []
    for type_seuil in presents(balayage):
        f = f1[f1.seuil == type_seuil]
        # K unique: F1 moyen sur les densites maximal
        k_unique = float(f.groupby("K").f1.mean().idxmax())
        for densite, g in f.groupby("densite"):
            k_opt = float(g.loc[g.f1.idxmax(), "K"])
            b = balayage[(balayage.seuil == type_seuil) & (balayage.densite == densite)]
            par_densite.append(dict(seuil=type_seuil, densite=densite, K=k_opt,
                                    **regroupe(b[b.K == k_opt])))
            unique.append(dict(seuil=type_seuil, densite=densite, K=k_unique,
                               **regroupe(b[b.K == k_unique])))
    return pd.DataFrame(par_densite), pd.DataFrame(unique)


def objets_au_K_optimal(objets, balayage, opt):
    """objets.csv complete d'une colonne 'trouve_<seuil>', au K optimal de chaque densite."""
    objets = objets.copy()
    for type_seuil in presents(opt):
        trouve = np.zeros(len(objets), dtype=bool)
        for _, l in opt[opt.seuil == type_seuil].iterrows():
            b = balayage[(balayage.seuil == type_seuil) & (balayage.densite == l.densite)
                         & (balayage.K == l.K)]
            for _, r in b.iterrows():
                lignes = (objets.densite == r.densite) & (objets.hologramme == r.hologramme)
                chaine = r.trouves if isinstance(r.trouves, str) else ""
                if len(chaine) == lignes.sum():
                    trouve[lignes.to_numpy()] = [c == "1" for c in chaine]
        objets["trouve_" + type_seuil] = trouve
    return objets


def rappel_par_classe(valeurs, trouve, classes):
    """Centres de classe, rappel et effectif, pour les classes non vides."""
    indice = np.digitize(valeurs, classes) - 1
    centres, rappels, effectifs = [], [], []
    for i in range(len(classes) - 1):
        dans = indice == i
        if dans.sum() >= 5:
            haut = classes[i + 1] if classes[i + 1] < 1000 else 2 * classes[i]
            centres.append(0.5 * (classes[i] + haut))
            rappels.append(trouve[dans].mean())
            effectifs.append(int(dans.sum()))
    return np.array(centres), np.array(rappels), np.array(effectifs)


# --- graphes ----------------------------------------------------------------------------
def graphes(opt, uni, objets_k, sortie, titre_reglages, marge_um):
    densites = sorted(opt.densite.unique())
    seuils = presents(opt)
    # un trace, un marqueur et une couleur fixes par type de seuil, d'une etude a l'autre
    style = {s: dict(sf.STYLE_SEUILS[s], markersize=6, linewidth=1.5) for s in SEUILS}
    # le panneau "par densite" montre le seuil du GUI s'il a ete mesure
    detail = "local MAD" if "local MAD" in seuils else seuils[0]
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
                         "axes.edgecolor": "#9c9c9c", "font.size": 10})

    def axe_densite(ax):
        ax.set_xscale("log")
        ax.set_xticks(densites)
        ax.set_xticklabels([str(d) for d in densites], fontsize=8)
        ax.minorticks_off()
        ax.set_xlabel("bacteria per hologram")

    # precision, rappel, F1: marqueurs pleins = K optimal par densite, creux = K unique
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharey=True)
    for ax, col, titre in zip(axes, ("precision", "rappel", "f1"),
                              ("Precision", "Recall", "F1")):
        for s in seuils:
            o = opt[opt.seuil == s].sort_values("densite")
            u = uni[uni.seuil == s].sort_values("densite")
            ax.plot(o.densite, o[col], label=sf.NOMS_SEUILS[s] + " (K per density)", **style[s])
            ax.plot(u.densite, u[col], **dict(sf.creux(style[s]), linewidth=1.0, markersize=5),
                    label="{} (single K = {:g})".format(sf.NOMS_SEUILS[s], u.K.iloc[0]))
        axe_densite(ax)
        ax.set_ylim(0, 1.02)
        ax.set_title(titre)
    axes[0].set_ylabel("mean over 10 holograms")
    axes[0].legend(fontsize=7.5, frameon=False, loc="lower left", ncol=1)
    fig.suptitle("Threshold types: K optimized per density (filled markers) or single K "
                 "(open) - "
                 + titre_reglages)
    fig.tight_layout()
    fig.savefig(os.path.join(sortie, "detection_vs_densite.png"), dpi=150)
    plt.close(fig)

    # K optimal selon la densite
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for s in seuils:
        o = opt[opt.seuil == s].sort_values("densite")
        ax.plot(o.densite, o.K, label=sf.NOMS_SEUILS[s], **style[s])
    axe_densite(ax)
    ax.set_yscale("log")
    ax.set_ylabel("optimal K")
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("Optimal K versus density: the more stable, the better a single K fits",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(sortie, "K_optimal_vs_densite.png"), dpi=150)
    plt.close(fig)

    # rappel selon l'orientation, au K optimal par densite; pas pour des spheres (phi NaN)
    if objets_k.phi.notna().any():
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
        for s in seuils:
            o = opt[opt.seuil == s].sort_values("densite")
            axes[0].plot(o.densite, o.rappel_couchees, label=sf.NOMS_SEUILS[s], **style[s])
            axes[1].plot(o.densite, o.rappel_debout, **style[s])
            axes[2].plot(o.densite, o.rappel_couchees / o.rappel_debout, **style[s])
        for ax, titre in zip(axes, (r"Recall, lying bacteria ($\phi$ > 60°)",
                                    r"Recall, standing bacteria ($\phi$ < 30°)",
                                    "Ratio lying / standing")):
            axe_densite(ax)
            ax.set_title(titre)
        axes[0].set_ylim(0, 1.02)
        axes[1].set_ylim(0, 1.02)
        axes[2].axhline(1, color="#9c9c9c", linewidth=0.8)
        axes[2].set_ylim(0, max(1.1, axes[2].get_ylim()[1]))
        axes[0].set_ylabel("fraction of bacteria found")
        axes[0].legend(fontsize=8, frameon=False, loc="lower left")
        fig.suptitle("Lying and standing bacteria, K optimized per density - "
                     + titre_reglages)
        fig.tight_layout()
        fig.savefig(os.path.join(sortie, "rappel_orientation.png"), dpi=150)
        plt.close(fig)

    # biais et ecart-type en X, Y, Z, au K optimal par densite
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), sharex=True)
    for j, (col, titre) in enumerate((("x", "x"), ("y", "y"), ("z", "z (depth)"))):
        for s in seuils:
            o = opt[opt.seuil == s].sort_values("densite")
            axes[0, j].plot(o.densite, o["biais_" + col] * 1e6, label=sf.NOMS_SEUILS[s],
                            **style[s])
            axes[1, j].plot(o.densite, o["ecart_type_" + col] * 1e6, **style[s])
        axes[0, j].axhline(0, color="#9c9c9c", linewidth=0.8)
        axes[0, j].set_title("error along " + titre)
        axes[1, j].set_ylim(bottom=0)
        axe_densite(axes[1, j])
    axes[0, 0].set_ylabel("bias, signed mean (µm)")
    axes[1, 0].set_ylabel("standard deviation (µm)")
    axes[0, 2].legend(fontsize=8, frameon=False)
    fig.suptitle("Position error of matched detections, K optimized per density - "
                 + titre_reglages)
    fig.tight_layout()
    fig.savefig(os.path.join(sortie, "erreur_XYZ_vs_densite.png"), dpi=150)
    plt.close(fig)

    # rappel selon une distance (plus proche voisin, bord): toutes densites confondues a
    # gauche, puis le seuil local MAD (celui du GUI) densite par densite a droite.
    # Le plus proche voisin ne porte que sur les objets comptes (hors bande du bord); la
    # distance au bord porte sur tous, puisque c'est elle qui justifie la bande.
    interieurs = objets_k[objets_k.distance_bord_um >= marge_um]
    for objets_g, colonne, classes, nom, titre in (
            (interieurs, "plus_proche_voisin_um", CLASSES_VOISIN,
             "rappel_vs_plus_proche_voisin.png", "nearest-neighbor distance (µm)"),
            (objets_k, "distance_bord_um", CLASSES_BORD, "rappel_vs_distance_bord.png",
             "distance to the image border (µm)")):
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
        for s in seuils:
            c, r, _ = rappel_par_classe(objets_g[colonne].to_numpy(),
                                        objets_g["trouve_" + s].to_numpy(), classes)
            axes[0].plot(c, r, label=sf.NOMS_SEUILS[s], **style[s])
        montrees = [d for d in densites if d in DENSITES_DETAIL]
        for i, d in enumerate(montrees):
            o = objets_g[objets_g.densite == d]
            c, r, _ = rappel_par_classe(o[colonne].to_numpy(),
                                        o["trouve_" + detail].to_numpy(), classes)
            axes[1].plot(c, r, **sf.style_serie(i), markersize=5, linewidth=1.2,
                         label="N = {}".format(d))
        for ax in axes:
            ax.set_xscale("log")
            ax.set_xlabel(titre)
            ax.set_ylim(0, 1.02)
            if colonne == "distance_bord_um":       # la bande exclue des scores
                ax.axvspan(ax.get_xlim()[0], marge_um, color="#e6e6e6", zorder=0)
                ax.text(marge_um, 0.04, " excluded band", fontsize=8, ha="right")
        axes[0].set_ylabel("recall (K optimized per density)")
        axes[0].set_title("all densities")
        axes[1].set_title(sf.NOMS_SEUILS[detail] + ", per density")
        axes[0].legend(fontsize=8, frameon=False, loc="lower right")
        axes[1].legend(fontsize=8, frameon=False, loc="lower right")
        fig.suptitle("Recall versus " + titre.split(" (")[0] + " - " + titre_reglages)
        fig.tight_layout()
        fig.savefig(os.path.join(sortie, nom), dpi=150)
        plt.close(fig)


def histogrammes_erreurs(erreurs, sortie, titre_reglages):
    """Histogramme des erreurs X, Y, Z de toutes les detections appariees, a K fixe."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    for ax, col, nom, pas in zip(axes, ("ex_um", "ey_um", "ez_um"),
                                 ("x", "y", "z (depth)"),
                                 (0.01, 0.01, 0.05)):
        e = erreurs[col].to_numpy()
        borne = np.percentile(np.abs(e), 99.5)
        ax.hist(e, bins=np.arange(-borne, borne + pas, pas), color="#257de0", alpha=0.85)
        ax.axvline(0, color="#9c9c9c", linewidth=0.8)
        ax.set_title("error along " + nom)
        ax.set_xlabel("detection - ground truth (µm)")
        ax.text(0.02, 0.97, "mean {:+.3f} µm\nstd. dev. {:.3f} µm\nmedian |e| {:.3f} µm\n"
                "95 % of |e| < {:.3f} µm\n{} detections".format(
                    e.mean(), e.std(), np.median(np.abs(e)), np.percentile(np.abs(e), 95),
                    len(e)), transform=ax.transAxes, va="top", fontsize=8.5)
    axes[0].set_ylabel("number of detections")
    fig.suptitle("Localization errors, all densities - " + titre_reglages)
    fig.tight_layout()
    fig.savefig(os.path.join(sortie, "histogramme_erreurs_XYZ.png"), dpi=150)
    plt.close(fig)


def main():
    global DISTANCE_INI         # --z-debut la change
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("--sum-size", type=int, default=11,
                        help="fenetre du critere de focus, en pixels (defaut 11)")
    parser.add_argument("--passe-haut", type=int, default=15,
                        help="rayon du filtre passe-haut, en pixels de Fourier (defaut 15)")
    parser.add_argument("--maille", type=int, nargs=2, default=(64, 25),
                        metavar=("XY", "Z"), help="maille des seuils locaux (defaut 64 25)")
    parser.add_argument("--zero-padding", type=int, default=0,
                        help="pixels de zeros ajoutes de chaque cote (defaut 0, comme le GUI)")
    parser.add_argument("--focus", default=FOCUS_DEFAUT, choices=FOCUS_COMPARES,
                        help="critere de focus (defaut SUM_OF_VARIANCE, celui du GUI)")
    parser.add_argument("--passe-bas", type=int, default=0,
                        help="rayon du filtre passe-bas, en pixels de Fourier (defaut 0: aucun)")
    parser.add_argument("--hologrammes", type=int, default=None,
                        help="ne mesurer que les premiers hologrammes de chaque densite")
    parser.add_argument("--z-debut", type=float, default=DISTANCE_INI * 1e6,
                        help="distance du premier plan reconstruit, en um (defaut 0); "
                             "le volume compte toujours {} plans de {:g} um".format(
                                 NB_PLANE, DZ * 1e6))
    parser.add_argument("--marge-bord", type=float, default=MARGE_BORD,
                        help="bande exclue des scores le long des bords, en um (defaut 10)")
    parser.add_argument("--seuils", nargs="+", default=list(SEUILS), choices=SEUILS,
                        help="types de seuil a mesurer (defaut: les quatre)")
    parser.add_argument("--K", type=float, default=None,
                        help="un seul K au lieu du balayage; garde chaque erreur")
    parser.add_argument("--sortie", default=ICI,
                        help="repertoire ou creer le sous-repertoire de resultats")
    parser.add_argument("--simu", default=SIMU,
                        help="repertoire des simulations (defaut 'HOLOGRAM_DATA/SIMULATION/BACTERIA')")
    parser.add_argument("--sans-mesure", action="store_true",
                        help="refait analyse et graphes depuis les CSV, sans GPU")
    a = parser.parse_args()
    maille_xy, maille_z = a.maille
    # debut du volume: une constante du module, lue par la propagation et les barycentres
    DISTANCE_INI = a.z_debut * 1e-6
    type_focus = Focus_type[a.focus]

    seuils = [s for s in SEUILS if s in a.seuils]
    grille = GRILLE_K if a.K is None else np.array([a.K])
    reglages = "ss{}_hp{}_m{}x{}".format(a.sum_size, a.passe_haut, maille_xy, maille_z)
    # titres des figures en anglais, comme la publication
    titre_reglages = "{} s = {}, high-pass {}, meshes {}x{}x{}".format(
        sf.NOMS_FOCUS[type_focus.name], a.sum_size, a.passe_haut, maille_xy, maille_xy,
        maille_z)
    if a.focus != FOCUS_DEFAUT:                 # les dossiers SUM_OF_VARIANCE gardent leur nom
        reglages += "_" + a.focus
    if a.passe_bas:
        reglages += "_pb{}".format(a.passe_bas)
        titre_reglages += ", low-pass {}".format(a.passe_bas)
    if a.z_debut:
        reglages += "_z{:g}".format(a.z_debut)
    if a.hologrammes is not None:
        reglages += "_h{}".format(a.hologrammes)
    if a.zero_padding:
        reglages += "_zp{}".format(a.zero_padding)
        titre_reglages += ", zero padding {} px".format(a.zero_padding)
    if seuils != list(SEUILS):
        reglages += "_" + "_".join(s.replace(" ", "-") for s in seuils)
    if a.K is not None:
        reglages += "_K{:g}".format(a.K)
        titre_reglages += ", K = {:g}".format(a.K)
    jeu = os.path.basename(os.path.normpath(a.simu))
    if os.path.normpath(a.simu) != os.path.normpath(SIMU):   # autre jeu que les bacteries
        reglages += "_" + jeu
        titre_reglages = jeu + ", " + titre_reglages
    sortie = os.path.join(os.path.abspath(a.sortie), "resultats_" + reglages)
    os.makedirs(sortie, exist_ok=True)
    chemins = {nom: os.path.join(sortie, nom + ".csv")
               for nom in ("objets", "balayage_K", "temps", "erreurs")}

    if a.sans_mesure:
        objets = pd.read_csv(chemins["objets"])
        balayage = pd.read_csv(chemins["balayage_K"], dtype={"trouves": str})
        if ("marge_bord_um" not in balayage
                or not np.allclose(balayage.marge_bord_um, a.marge_bord)):
            sys.exit("balayage_K.csv n'a pas ete mesure avec une marge au bord de {:g} um:"
                     " relancer la mesure".format(a.marge_bord))
        temps = pd.read_csv(chemins["temps"])
        erreurs = (pd.read_csv(chemins["erreurs"]) if os.path.exists(chemins["erreurs"])
                   else pd.DataFrame())
    else:
        objets, balayage, temps, erreurs = mesure(type_focus, a.sum_size, a.passe_haut,
                                                  maille_xy, maille_z, a.zero_padding,
                                                  seuils, grille, a.simu,
                                                  a.marge_bord * 1e-6, a.passe_bas,
                                                  a.hologrammes)
        objets.to_csv(chemins["objets"], index=False)
        balayage.to_csv(chemins["balayage_K"], index=False)
        temps.to_csv(chemins["temps"], index=False)
        if len(erreurs):
            erreurs.to_csv(chemins["erreurs"], index=False)

    opt, uni = analyse(balayage)
    opt.to_csv(os.path.join(sortie, "K_optimal_par_densite.csv"), index=False)
    uni.to_csv(os.path.join(sortie, "K_unique.csv"), index=False)
    objets_k = objets_au_K_optimal(objets, balayage, opt)
    objets_k.to_csv(os.path.join(sortie, "objets_K_optimal.csv"), index=False)

    print("\nScores sur la zone a plus de {:g} um des quatre bords".format(a.marge_bord))
    for type_seuil in presents(opt):
        o = opt[opt.seuil == type_seuil].sort_values("densite")
        u = uni[uni.seuil == type_seuil].sort_values("densite")
        print("\n{}  (K unique {:g}: F1 moyen {:.3f} ; K par densite: F1 moyen {:.3f})".format(
            type_seuil, u.K.iloc[0], u.f1.mean(), o.f1.mean()))
        print("{:>6}{:>8}{:>11}{:>8}{:>7}{:>10}{:>8}{:>10}{:>18}{:>18}{:>18}".format(
            "N", "K opt", "precision", "rappel", "F1", "couchees", "debout", "F1 K uniq",
            "X biais/sigma um", "Y biais/sigma um", "Z biais/sigma um"))
        for (_, l), (_, lu) in zip(o.iterrows(), u.iterrows()):
            print("{:>6}{:>8g}{:>11.3f}{:>8.3f}{:>7.3f}{:>10.3f}{:>8.3f}{:>10.3f}".format(
                l.densite, l.K, l.precision, l.rappel, l.f1, l.rappel_couchees,
                l.rappel_debout, lu.f1) + "".join(
                "{:>10.3f}/{:<7.3f}".format(l["biais_" + c] * 1e6, l["ecart_type_" + c] * 1e6)
                for c in ("x", "y", "z")))

    print("\nRappel selon la distance au bord, tous les objets, K optimal par densite")
    for type_seuil in presents(opt):
        c, r, n = rappel_par_classe(objets_k.distance_bord_um.to_numpy(),
                                    objets_k["trouve_" + type_seuil].to_numpy(), CLASSES_BORD)
        print("   {:<13}".format(type_seuil) + "  ".join(
            "{:.0f} um: {:.3f} ({})".format(ci, ri, ni) for ci, ri, ni in zip(c, r, n)))

    print("\nTemps median par hologramme (ms)")
    print(temps.groupby("etape").ms.median().round(0).to_string())

    graphes(opt, uni, objets_k, sortie, titre_reglages, a.marge_bord)
    if len(erreurs):
        histogrammes_erreurs(erreurs, sortie, titre_reglages)
        print("\nErreurs (um), toutes densites: moyenne / ecart-type")
        for col in ("ex_um", "ey_um", "ez_um"):
            print("   {}  {:+.3f} / {:.3f}".format(col[1], erreurs[col].mean(),
                                                   erreurs[col].std()))
    print("\nresultats dans {}".format(sortie))
    return 0


if __name__ == "__main__":
    sys.exit(main())
