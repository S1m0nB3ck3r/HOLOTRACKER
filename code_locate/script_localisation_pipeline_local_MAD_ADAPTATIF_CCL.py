# -*- coding: utf-8 -*-

"""
Filename: script_localisation_pipeline_local_MAD_ADAPTATIF_CCL.py

Description:
seuil LOCAL MAD, composantes connexes, puis DECOUPAGE ADAPTATIF des composantes qui contiennent
plusieurs objets ("MAD adaptatif", methode de Michel Gross).

C'est script_localisation_pipeline_local_MAD_CCL.py, a l'identique jusqu'aux barycentres, plus
une seconde passe. Elle n'est PAS dans l'application graphique: voir "Pourquoi ce n'est pas le
defaut" plus bas.

Le probleme: deux objets proches donnent une seule composante au seuil local MAD, parce que leurs
reponses de focus se touchent au-dessus du seuil. On ne sort alors qu'un barycentre, entre les
deux.

L'idee: a l'interieur de la composante il reste souvent deux sommets separes par un col. On
remonte le seuil de cette seule composante, K + 5, K + 10... jusqu'a 100, et l'on regarde ce qui
en reste. Le premier niveau ou elle se coupe en 2 a 4 coeurs nets, bien separes et qui tiennent
encore au niveau suivant, remplace la composante par ses coeurs. Sinon elle est gardee telle
quelle. Ce n'est pas une nouvelle segmentation du volume: seules les composantes de la premiere
passe sont reprises, une par une.

Le seuil ne fait que monter: un objet garde sa taille ou retrecit, jamais il ne grossit. Le seuil
local vaut fond + K x sigma dans chaque maille (sigma = 1,4826 x MAD): un voxel passe le seuil de
facteur K si et seulement si r = (focus - fond) / sigma > K. On calcule donc r une fois par
composante, et la recouper au niveau K revient a garder r > K.

Ce qui se lit dans le CSV:
  - la position d'un coeur est le barycentre des seuls voxels au-dessus de son niveau de coupe, et
    son nombre de voxels est celui du coeur: il n'est PAS comparable au nombre de voxels d'une
    composante non coupee (le filtre min/max voxel est applique apres le decoupage);
  - les colonnes sont celles du GUI: le fichier se relit tel quel dans HoloTracker Link.

Mesures (report_mad_adaptatif/RAPPORT.md, 2026-12-11, K de base 25, simulations):
  - paires de bacteries resolues: 0,275 -> 0,345 (+25 %), sans couper a tort un objet seul; mais
    d50 et d90 ne bougent presque pas: le gain porte sur les distances intermediaires;
  - densite de 10 a 500 bacteries: F1 0,970 -> 0,971 (+0,003 a N = 500), temps x 3,5 a N = 500;
  - films simules: interruptions de trajectoires 16 -> 8, IDF1 +0,001 a +0,004.

Pourquoi ce n'est pas le defaut: le gain est reel mais modeste, pour une douzaine de reglages et
150 lignes de plus. Le projet privilegie un pipeline simple; ce script le garde a portee de main.
Le code du decoupage est celui de report_mad_adaptatif/decoupage_adaptatif.py, qui a servi aux
mesures et reproduit le code de Michel (0 voxel different, memes composantes coupees).

Author: Simon BECKER (reecriture de la methode de Michel Gross)
mail: simon.becker@univ-lorraine.fr
Date: 2026-12-15

License:
GNU General Public License v3.0

Copyright (C) [2026] Simon BECKER

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program. If not, see <https://www.gnu.org/licenses/>.
"""

import cupy as cp
import numpy as np
import time
import os
from scipy import ndimage as sp_ndimage
from scipy.optimize import linear_sum_assignment
from traitement_holo import *
import propagation as propag
import focus
from focus import Focus_type
from CCL3D import mailles_fond_mad, calc_threshold_local, CCL3D, CCA_CUDA_float, CCL_filter, type_threshold
import pandas as pd

# --------------------------------------------------------------- ou lire, ou ecrire
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
path = os.path.join(project_root, 'HOLOGRAM_DATA', 'REEL', 'bacteria 1')
result_filename = os.path.join(path, 'result_local_MAD_ADAPTATIF_CCL.csv')
type_image = 'bmp'

# --------------------------------------------------------------- hologramme et volume
# Toutes les distances sont en METRES, comme dans l'application graphique.
medium_wavelenght = 660e-9 / 1.33
cam_magnification = 40.0
cam_nb_pix_X = 1024
cam_nb_pix_Y = 1024
cam_pix_size = 7e-6
nb_plane = 240              # 240 plans de 0,5 um: le volume va de 0 a 119,5 um
dx = cam_pix_size / cam_magnification
dy = cam_pix_size / cam_magnification
dz = 0.5e-6
distance_ini = 0.0          # distance de propagation du premier plan, en metres
filtre_passe_haut = 15      # filtre spectral, en pixels de la transformee
filtre_passe_bas = 0        # 0 = pas de passe-bas: passe-haut seul, comme le GUI

# --------------------------------------------------------------- critere de focus
type_focus = Focus_type.SUM_OF_VARIANCE
sum_size = 9                # 1,6 um, la taille d'une bacterie sur l'image (0,175 um/pixel)

# --------------------------------------------------------------- seuil (premiere passe)
nb_StdVar_threshold = 25.0  # K de base, celui de local_MAD_CCL et des mesures
maille_xy = 64              # 11,2 um avec un pixel de 0,175 um
maille_z = 25               # 12,5 um avec un pas de 0,5 um
pas_z = 5                   # sous-echantillonnage de la maille pour les tris (voir local_MAD_CCL)
pas_xy = 4

# --------------------------------------------------------------- detection
n_connectivity = 26
min_voxel = 0               # 0 = pas de filtre; applique APRES le decoupage
max_voxel = 0

# --------------------------------------------------------------- decoupage adaptatif (seconde passe)
# Les reglages du profil 'balanced' de Michel, en metres.
reglages_decoupage = {
    # quelles composantes examiner
    'voxels_min_examen': 50,          # en dessous, la composante est gardee telle quelle
    'etendue_min_z': 2.0e-6,          # ... et il faut qu'elle s'etende sur au moins 2 um en Z
    'etendue_min_xy': 0.8e-6,         #     ou sur au moins 0,8 um en X ou en Y
    # niveaux de coupe: K + pas_K, K + 2 pas_K, ... jusqu'a K_max compris
    'pas_K': 5,
    'K_max': 100,
    # ce qui compte comme morceau, puis comme coeur
    'voxels_min_morceau': 10,         # un morceau plus petit est ignore
    'voxels_min_coeur': 18,           # un coeur a au moins 18 voxels
    'sommet_relatif_min': 0.28,       # sommet du coeur >= 28 % du sommet de la composante
    'sommet_sur_niveau_min': 1.12,    # et >= 1,12 x le niveau de coupe: un vrai sommet
    'nb_coeurs_max': 4,               # 2 a 4 coeurs, sinon c'est de la fragmentation
    # deux coeurs doivent etre hors d'un ellipsoide de ces demi-axes l'un autour de l'autre
    'separation_xy': 0.8e-6,
    'separation_z': 2.0e-6,
    # au niveau suivant, chaque coeur doit se retrouver a moins de cette distance
    'persistance_max': 1.0e-6,
}


# =============================================================================================
# Le decoupage adaptatif. Les fonctions sont lues de bas en haut: decoupage_adaptatif() en fin
# de section appelle les autres.
# =============================================================================================

# Boite englobante de chaque composante, en une passe sur le volume: chaque voxel etiquete
# repousse les bornes de sa composante par des min/max atomiques (directs en C).
noyau_boites = cp.RawKernel(r'''
extern "C" __global__
void boites_englobantes(const int* labels, int* boites, int nx, int ny, int nz)
{
    long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= (long long)nx * ny * nz) return;
    int l = labels[i] - 1;                  // etiquette 0 = fond
    if (l < 0) return;
    int x = (int)(i % nx);
    int y = (int)((i / nx) % ny);
    int z = (int)(i / ((long long)nx * ny));
    atomicMin(boites + 6 * l + 0, z);  atomicMax(boites + 6 * l + 3, z);
    atomicMin(boites + 6 * l + 1, y);  atomicMax(boites + 6 * l + 4, y);
    atomicMin(boites + 6 * l + 2, x);  atomicMax(boites + 6 * l + 5, x);
}
''', 'boites_englobantes')


def boites_englobantes(d_labels, nb_composantes):
    """(nb, 6): (zmin, ymin, xmin, zmax, ymax, xmax) de chaque composante, bornes comprises.
    La ligne n est l'etiquette n + 1."""
    d_labels = cp.ascontiguousarray(d_labels, dtype=cp.int32)
    nz, ny, nx = d_labels.shape
    grand = np.iinfo(np.int32).max
    d_boites = cp.tile(cp.array([grand, grand, grand, -1, -1, -1], dtype=cp.int32),
                       (nb_composantes, 1))
    nb_threads = 256
    nb_blocs = (nz * ny * nx + nb_threads - 1) // nb_threads
    noyau_boites((nb_blocs,), (nb_threads,),
                 (d_labels, d_boites, np.int32(nx), np.int32(ny), np.int32(nz)))
    return cp.asnumpy(d_boites)


def ecart_au_fond(focus_boite, coin, fond, sigma, mailles):
    """r = (focus - fond) / sigma pour chaque voxel de la boite: le K auquel il disparaitrait.

    fond et sigma sont les grilles par maille de mailles_fond_mad, interpolees au voxel comme
    calc_threshold_local interpole le seuil: trilineaire, la valeur d'une maille en son centre,
    constante au-dela des mailles du bord. coin: indices (z, y, x) du premier voxel de la boite.
    """
    maille_z, maille_y, maille_x = mailles
    nz, ny, nx = focus_boite.shape
    k, j, i = np.meshgrid(np.arange(coin[0], coin[0] + nz),
                          np.arange(coin[1], coin[1] + ny),
                          np.arange(coin[2], coin[2] + nx), indexing='ij')
    # position du voxel dans la grille des mailles: le centre de la maille 0 est en 0
    dans_grille = np.array([(k + 0.5) / maille_z - 0.5,
                            (j + 0.5) / maille_y - 0.5,
                            (i + 0.5) / maille_x - 0.5])
    fond_voxel = sp_ndimage.map_coordinates(fond, dans_grille, order=1, mode='nearest')
    sigma_voxel = sp_ndimage.map_coordinates(sigma, dans_grille, order=1, mode='nearest')
    return (focus_boite - fond_voxel) / np.maximum(sigma_voxel, 1e-20)


def morceaux_au_niveau(r, focus_boite, coin, K, voxels_min):
    """Ce qui reste de la composante recoupee au niveau K (r > K, connexite 26): une liste de
    morceaux d'au moins voxels_min voxels, avec leur barycentre pondere par le focus (m, ordre
    x, y, z comme CCA_CUDA_float), leur nombre de voxels et leur sommet (le plus grand r)."""
    etiquettes, _ = sp_ndimage.label(r > K, structure=np.ones((3, 3, 3)))
    morceaux = []
    for n, tranche in enumerate(sp_ndimage.find_objects(etiquettes), start=1):
        if tranche is None:
            continue
        dedans = etiquettes[tranche] == n
        nb_voxels = int(dedans.sum())
        if nb_voxels < voxels_min:
            continue
        poids = focus_boite[tranche] * dedans
        total = poids.sum()
        kk, jj, ii = np.indices(poids.shape)
        # indice dans le volume = coin de la boite + debut de la tranche + indice local
        z = coin[0] + tranche[0].start + np.sum(poids * kk) / total
        y = coin[1] + tranche[1].start + np.sum(poids * jj) / total
        x = coin[2] + tranche[2].start + np.sum(poids * ii) / total
        morceaux.append({'position': np.array([x * dx, y * dy, distance_ini + z * dz]),
                         'voxels': nb_voxels,
                         'sommet': float(r[tranche][dedans].max())})
    return morceaux


def coeurs_separes(coeurs, reglages):
    """Vrai si chaque coeur est hors de l'ellipsoide (separation_xy, separation_z) des autres."""
    p = np.array([c['position'] for c in coeurs])
    e = p[:, None, :] - p[None, :, :]
    distance = np.sqrt((e[:, :, 0] ** 2 + e[:, :, 1] ** 2) / reglages['separation_xy'] ** 2
                       + e[:, :, 2] ** 2 / reglages['separation_z'] ** 2)
    np.fill_diagonal(distance, np.inf)
    return distance.min() >= 1.0


def coeurs_persistants(coeurs, morceaux_suivants, reglages):
    """Vrai si, au niveau de coupe suivant, chaque coeur se retrouve a moins de
    persistance_max d'un morceau distinct (affectation de cout minimal)."""
    if morceaux_suivants is None:           # au niveau suivant, la composante ne se coupe plus
        return False
    voxels_min = max(reglages['voxels_min_morceau'], reglages['voxels_min_coeur'] // 2)
    suivants = [m for m in morceaux_suivants if m['voxels'] >= voxels_min]
    if len(suivants) < len(coeurs):
        return False
    p = np.array([c['position'] for c in coeurs])
    q = np.array([m['position'] for m in suivants])
    distance = np.linalg.norm(p[:, None, :] - q[None, :, :], axis=2)
    lignes, colonnes = linear_sum_assignment(distance)
    return len(lignes) == len(coeurs) and distance[lignes, colonnes].max() <= reglages['persistance_max']


def coupe_acceptee(niveaux, sommet_composante, reglages):
    """Le premier niveau de coupe acceptable, du plus bas au plus haut: (K, coeurs), ou None.
    niveaux: {j: (K, morceaux)} pour les niveaux ou la composante se coupe en au moins deux
    morceaux; j est le rang du niveau, le niveau suivant est j + 1."""
    for j in sorted(niveaux):
        K, morceaux = niveaux[j]
        # 1. les coeurs: assez gros, et de vrais sommets
        coeurs = [m for m in morceaux
                  if m['voxels'] >= reglages['voxels_min_coeur']
                  and m['sommet'] >= max(reglages['sommet_relatif_min'] * sommet_composante,
                                         reglages['sommet_sur_niveau_min'] * K)]
        # 2. un nombre plausible de coeurs
        if not 2 <= len(coeurs) <= reglages['nb_coeurs_max']:
            continue
        # 3. assez eloignes les uns des autres
        if not coeurs_separes(coeurs, reglages):
            continue
        # 4. et toujours la au niveau suivant
        suivant = niveaux.get(j + 1)
        if not coeurs_persistants(coeurs, suivant[1] if suivant else None, reglages):
            continue
        return K, coeurs
    return None


def decoupage_adaptatif(d_focus_volume, d_labels, features, infos, K_base, reglages):
    """Remplace chaque composante qui se coupe nettement par ses coeurs.

    features: les barycentres de CCA_CUDA_float, au format (n, 5): i_image, x, y, z (m), voxels.
    Rend les nouvelles features, au meme format, et le nombre de composantes coupees.
    """
    nb = len(features)
    boites = boites_englobantes(d_labels, nb)
    fond = cp.asnumpy(infos['fond'])
    sigma = cp.asnumpy(infos['sigma'])
    K_coupes = [K_base + reglages['pas_K'] * (j + 1)
                for j in range(int((reglages['K_max'] - K_base) // reglages['pas_K']))]
    marge = 1e-9                            # 4 plans x 0,5 um doivent bien faire 2 um

    sortie, nb_coupees = [], 0
    for n in range(nb):
        composante = features[n]
        if not np.all(np.isfinite(composante)):
            continue
        z0, y0, x0, z1, y1, x1 = boites[n]
        examinee = (composante[4] >= reglages['voxels_min_examen']
                    and ((z1 - z0) * dz >= reglages['etendue_min_z'] * (1 - marge)
                         or max(x1 - x0, y1 - y0) * dx >= reglages['etendue_min_xy'] * (1 - marge)))

        coupe = None
        if examinee:
            boite = (slice(z0, z1 + 1), slice(y0, y1 + 1), slice(x0, x1 + 1))
            focus_boite = cp.asnumpy(d_focus_volume[boite])
            r = ecart_au_fond(focus_boite, (z0, y0, x0), fond, sigma, infos['mailles'])
            r[cp.asnumpy(d_labels[boite]) != n + 1] = 0.0   # les autres composantes ne comptent pas
            sommet = r.max()
            niveaux = {}
            for j, K in enumerate(K_coupes):
                if K >= sommet:
                    break
                morceaux = morceaux_au_niveau(r, focus_boite, (z0, y0, x0), K,
                                              reglages['voxels_min_morceau'])
                if len(morceaux) >= 2:
                    niveaux[j] = (K, morceaux)
            coupe = coupe_acceptee(niveaux, sommet, reglages)

        if coupe is None:
            sortie.append(composante)
        else:
            nb_coupees += 1
            for c in coupe[1]:
                sortie.append([composante[0], *c['position'], c['voxels']])
    return np.array(sortie, dtype=np.float32).reshape(-1, 5), nb_coupees


# --------------------------------------------------------------- allocations GPU
d_fft_holo = cp.zeros(shape = (cam_nb_pix_Y, cam_nb_pix_X), dtype = cp.complex64)
d_fft_holo_filtered = cp.zeros(shape = (cam_nb_pix_Y, cam_nb_pix_X), dtype = cp.complex64)
d_fft_holo_propag = cp.zeros(shape = (cam_nb_pix_Y, cam_nb_pix_X), dtype = cp.complex64)
d_holo_filtered = cp.zeros(shape = (cam_nb_pix_Y, cam_nb_pix_X), dtype = cp.float32)
d_holo_propag = cp.zeros(shape = (cam_nb_pix_Y, cam_nb_pix_X), dtype = cp.complex64)
d_KERNEL = cp.zeros(shape = (cam_nb_pix_Y, cam_nb_pix_X), dtype = cp.complex64)
d_volume_module = cp.zeros(shape = (nb_plane, cam_nb_pix_Y, cam_nb_pix_X), dtype = cp.float32)
d_bin_volume_focus = cp.zeros(shape = (nb_plane, cam_nb_pix_Y, cam_nb_pix_X), dtype = cp.bool_)

# --------------------------------------------------------------- hologramme moyen
chemin_cache = os.path.join(path, 'mean', 'mean_holo.npy')
if os.path.exists(chemin_cache):
    h_mean_holo = np.load(chemin_cache)
else:
    h_mean_holo, _, _ = calc_holo_moyen(
        lister_images(path, type_image),
        type_moyenne='arithmetique',
        taille=(cam_nb_pix_X, cam_nb_pix_Y),
        fichiers_sortie=(chemin_cache,))

i_image = 0
if os.path.exists(result_filename):
    os.remove(result_filename)

# Entete identique a celle du CSV du GUI: relisible tel quel par HoloTracker Link.
colonnes = ['HOLOGRAM NUMBER', 'OBJECT NUMBER', 'X POSITION (m)', 'Y POSITION (m)',
            'Z POSITION (m)', 'NUMBER OF VOXEL']

# --------------------------------------------------------------- un hologramme a la fois
for image in sorted(os.listdir(path)):
    if (image.split('.')[-1].lower() == type_image.lower()):

        ini_time = time.perf_counter()
        i_image += 1
        h_holo = read_image(os.path.join(path, image), cam_nb_pix_X, cam_nb_pix_Y)

        # nettoyage par l'hologramme moyen (division)
        h_holo = h_holo / h_mean_holo
        d_holo = cp.asarray(h_holo)

        # propagation du volume par spectre angulaire, puis module du champ
        propag.volume_propag_angular_spectrum_to_module(
            d_holo, d_fft_holo, d_fft_holo_filtered, d_KERNEL,
            d_holo_filtered, d_fft_holo_propag, d_holo_propag, d_volume_module,
            medium_wavelenght, cam_magnification, cam_pix_size, cam_nb_pix_X, cam_nb_pix_Y,
            distance_ini, dz, nb_plane, filtre_passe_haut, filtre_passe_bas)

        # critere de focus, sur place: le volume de modules devient volume de focus
        focus.focus(d_volume_module, d_volume_module, sum_size, type_focus)

        # premiere passe: seuil local MAD, composantes connexes, barycentres
        infos = mailles_fond_mad(d_volume_module, nb_StdVar_threshold,
                                 maille_xy, maille_z, pas_z, pas_xy)
        d_seuil, _ = calc_threshold_local(d_volume_module, nb_StdVar_threshold,
                                          maille_xy, maille_z, infos=infos)
        d_labels, number_of_labels = CCL3D(d_bin_volume_focus, d_volume_module,
                                           type_threshold.THRESHOLD, d_seuil, n_connectivity)
        del d_seuil
        cp.get_default_memory_pool().free_all_blocks()
        features = CCA_CUDA_float(d_labels, d_volume_module, number_of_labels, i_image,
                                  cam_nb_pix_X, cam_nb_pix_Y, nb_plane,
                                  dx, dy, dz, z_offset=distance_ini)
        t_premiere_passe = time.perf_counter()

        # seconde passe: les composantes qui contiennent plusieurs objets sont coupees.
        # Elle a besoin des etiquettes: on ne les libere qu'apres.
        nb_avant = len(features)
        features, nb_coupees = decoupage_adaptatif(d_volume_module, d_labels, features, infos,
                                                   nb_StdVar_threshold, reglages_decoupage)
        del d_labels
        cp.get_default_memory_pool().free_all_blocks()
        if min_voxel > 0 or max_voxel > 0:
            features = CCL_filter(features, min_voxel, max_voxel)
        t_fin = time.perf_counter()

        positions = pd.DataFrame({
            'HOLOGRAM NUMBER': features[:, 0].astype(np.int64),
            'OBJECT NUMBER': np.arange(1, len(features) + 1),
            'X POSITION (m)': features[:, 1],
            'Y POSITION (m)': features[:, 2],
            'Z POSITION (m)': features[:, 3],
            'NUMBER OF VOXEL': features[:, 4].astype(np.int64)})
        positions.to_csv(result_filename, mode='a', index=False,
                         header=not os.path.exists(result_filename), columns=colonnes)

        print("hologramme {:>3} : {:>4} composantes, {:>2} coupees -> {:>4} objets, {:.2f} s "
              "(dont decoupage {:.2f} s)".format(
                  i_image, nb_avant, nb_coupees, len(features), t_fin - ini_time,
                  t_fin - t_premiere_passe))

print("\n{} hologrammes traites, resultats dans {}".format(i_image, result_filename))
