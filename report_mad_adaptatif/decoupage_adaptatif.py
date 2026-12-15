# -*- coding: utf-8 -*-

"""
Filename: decoupage_adaptatif.py

Description:
Decoupage adaptatif des composantes ("MAD adaptatif", methode de Michel Gross), tel qu'il a
ete mesure par etude_mad_adaptatif.py. Il a vecu dans code_locate/CCL3D.py le 2026-12-11, puis
en est sorti le meme jour: gain reel mais modeste (paires resolues +25 %, F1 en densite
+0,003, interruptions de trajectoires divisees par deux sur les films simules) pour 280 lignes
et 12 reglages de plus. HOLOTRACKER garde un pipeline simple; ce module reste ici, avec l'etude
qui l'utilise, pour que la mesure soit reproductible.

Entree: le volume de focus, les etiquettes de CCL3D, les barycentres de CCA_CUDA_float et les
grilles de mailles de CCL3D.mailles_fond_mad, au seuil local MAD de base.

Author: Simon BECKER (reecriture de la methode de Michel Gross)
License: GNU General Public License v3.0
"""

import cupy as cp
import numpy as np
from scipy import ndimage as sp_ndimage
from scipy.optimize import linear_sum_assignment


# =============================================================================================
# Decoupage adaptatif des composantes ("MAD adaptatif")
# =============================================================================================
#
# Methode de Michel Gross (holotracker_py, adaptive_ccl.py, profil 'balanced'), reecrite ici
# a l'identique dans son principe et ses reglages.
#
# Le probleme: deux objets proches donnent une seule composante au seuil local MAD, parce que
# leurs reponses de focus se touchent au-dessus du seuil. On ne sort alors qu'un barycentre,
# entre les deux.
#
# L'idee: a l'interieur de la composante il reste souvent deux sommets separes par un col.
# On remonte le seuil de cette seule composante, K_base + 5, + 10... jusqu'a 100, et l'on
# regarde ce qui en reste. Le premier niveau ou la composante se coupe en 2 a 4 coeurs nets,
# bien separes et qui tiennent encore au niveau suivant, remplace la composante par ses
# coeurs. Sinon la composante est gardee telle quelle.
#
# Le seuil ne fait que monter: un objet garde sa taille ou retrecit, jamais il ne grossit.
#
# Ce qui se lit dans la sortie:
#   - la position d'un coeur est le barycentre des seuls voxels au-dessus de son niveau de
#     coupe, et son nombre de voxels est celui du coeur: il n'est PAS comparable au nombre de
#     voxels d'une composante non coupee;
#   - les voxels de la composante sous le niveau de coupe sont abandonnes.
#
# Les distances sont en metres, comme dans tout le projet (Michel travaillait en um).

REGLAGES_DECOUPAGE = {
    # quelles composantes examiner
    'voxels_min_examen': 50,          # en dessous, la composante est gardee telle quelle
    'etendue_min_z': 2.0e-6,          # ... et il faut qu'elle s'etende sur au moins 2 um en Z
    'etendue_min_xy': 0.8e-6,         #     ou sur au moins 0,8 um en X ou en Y
    # niveaux de coupe: K_base + pas_K, K_base + 2 pas_K, ... jusqu'a K_max compris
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


# Boite englobante de chaque composante. Une simple passe sur le volume: chaque voxel
# etiquete repousse les bornes de sa composante par des operations atomiques. Ecrit en C
# (comme dans adaptive_ccl.py) parce que les min/max atomiques y sont directs.
_noyau_boites = cp.RawKernel(r'''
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
    """Boite de chaque composante, en indices de voxels: tableau (nb, 6) de
    (zmin, ymin, xmin, zmax, ymax, xmax), bornes comprises. La ligne n est l'etiquette n + 1."""
    d_labels = cp.ascontiguousarray(d_labels, dtype=cp.int32)
    nz, ny, nx = d_labels.shape
    grand = np.iinfo(np.int32).max
    d_boites = cp.tile(cp.array([grand, grand, grand, -1, -1, -1], dtype=cp.int32),
                       (nb_composantes, 1))
    nb_threads = 256
    nb_blocs = (nz * ny * nx + nb_threads - 1) // nb_threads
    _noyau_boites((nb_blocs,), (nb_threads,),
                  (d_labels, d_boites, np.int32(nx), np.int32(ny), np.int32(nz)))
    return cp.asnumpy(d_boites)


def ecart_au_fond(focus_boite, coin, fond, sigma, mailles):
    """De combien de sigma chaque voxel de la boite depasse le fond local: r = (focus - fond) / sigma.

    fond et sigma sont les grilles par maille de mailles_fond_mad (en numpy), interpolees au
    voxel exactement comme calc_threshold_local interpole le seuil: trilineaire, la valeur
    d'une maille est en son centre, et elle reste constante au-dela des mailles du bord.
    Le seuil etant lineaire en K (fond + K x sigma), un voxel passe le seuil de facteur K si et
    seulement si r > K: r est le K auquel le voxel disparaitrait.

    coin: indices (z, y, x) du premier voxel de la boite dans le volume.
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


def morceaux_au_niveau(r, focus_boite, coin, K, dx, dy, dz, z_offset, voxels_min):
    """Ce qui reste de la composante quand on la recoupe au niveau K (r > K, connexite 26).

    Rend une liste de morceaux d'au moins voxels_min voxels, chacun un dictionnaire:
        'position'  barycentre pondere par le focus, en metres (x, y, z), comme device_CCA
        'voxels'    nombre de voxels du morceau
        'sommet'    plus grand r du morceau (en sigma au-dessus du fond)
    """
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
        # indice dans le volume entier = coin de la boite + debut de la tranche + indice local
        z = coin[0] + tranche[0].start + np.sum(poids * kk) / total
        y = coin[1] + tranche[1].start + np.sum(poids * jj) / total
        x = coin[2] + tranche[2].start + np.sum(poids * ii) / total
        morceaux.append({'position': np.array([x * dx, y * dy, z_offset + z * dz]),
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
    # Le seuil de taille de Michel: max(10, voxels_min_coeur / 2). Son autre condition
    # (sommet >= niveau suivant) est toujours vraie pour un morceau de ce niveau.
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
    """Le premier niveau de coupe acceptable, du plus bas au plus haut, ou None.

    niveaux: {j: (K, morceaux)} pour les seuls niveaux ou la composante se coupe en au moins
    deux morceaux; j est le rang du niveau (0 pour K_base + pas_K), si bien que le niveau
    suivant est j + 1. Rend (K, coeurs).
    """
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


def decoupage_adaptatif(d_focus_volume, d_labels, features, infos, K_base, dx, dy, dz,
                        z_offset=0.0, reglages=None):
    """Recoupe les composantes qui contiennent plusieurs objets (voir l'en-tete de la section).

    S'appelle apres le pipeline habituel, avec ce qu'il a produit:
        d_focus_volume   le volume de focus
        d_labels         les etiquettes de CCL3D (seuil local MAD de facteur K_base)
        features         les barycentres de CCA_CUDA_float sur ces etiquettes
        infos            le dictionnaire de mailles_fond_mad qui a servi au seuil
        K_base           le facteur de ce seuil
        dx, dy, dz, z_offset   comme pour CCA_CUDA_float

    Rend (features, niveaux, parents, journal):
        features   (n, 5) au format de CCA_CUDA_float: i_image, x, y, z (m), nombre de voxels;
                   une composante coupee y est remplacee par ses coeurs
        niveaux    le K de chaque ligne: K_base si la composante est gardee, le niveau de
                   coupe sinon
        parents    pour chaque ligne, l'indice de la composante d'origine dans features
        journal    une entree par composante coupee
    """
    if reglages is None:
        reglages = REGLAGES_DECOUPAGE
    nb = len(features)
    boites = boites_englobantes(d_labels, nb)
    fond = cp.asnumpy(infos['fond'])
    sigma = cp.asnumpy(infos['sigma'])
    K_coupes = [K_base + reglages['pas_K'] * (j + 1)
                for j in range(int((reglages['K_max'] - K_base) // reglages['pas_K']))]
    # comparaison des etendues avec une marge: 4 plans x 0,5 um doivent bien faire 2 um
    marge = 1e-9

    sortie, niveaux_sortie, parents, journal = [], [], [], []
    for n in range(nb):
        composante = features[n]
        if not np.all(np.isfinite(composante)):
            continue
        z0, y0, x0, z1, y1, x1 = boites[n]
        etendue_z = (z1 - z0) * dz
        etendue_xy = max(x1 - x0, y1 - y0) * dx
        examinee = (composante[4] >= reglages['voxels_min_examen']
                    and (etendue_z >= reglages['etendue_min_z'] * (1 - marge)
                         or etendue_xy >= reglages['etendue_min_xy'] * (1 - marge)))

        coupe = None
        if examinee:
            boite = (slice(z0, z1 + 1), slice(y0, y1 + 1), slice(x0, x1 + 1))
            focus_boite = cp.asnumpy(d_focus_volume[boite])
            dans_composante = cp.asnumpy(d_labels[boite]) == n + 1
            r = ecart_au_fond(focus_boite, (z0, y0, x0), fond, sigma, infos['mailles'])
            r[~dans_composante] = 0.0       # les autres composantes de la boite ne comptent pas
            sommet = r.max()
            niveaux = {}
            for j, K in enumerate(K_coupes):
                if K >= sommet:
                    break
                morceaux = morceaux_au_niveau(r, focus_boite, (z0, y0, x0), K, dx, dy, dz,
                                              z_offset, reglages['voxels_min_morceau'])
                if len(morceaux) >= 2:
                    niveaux[j] = (K, morceaux)
            coupe = coupe_acceptee(niveaux, sommet, reglages)

        if coupe is None:
            sortie.append(composante)
            niveaux_sortie.append(K_base)
            parents.append(n)
        else:
            K, coeurs = coupe
            for c in coeurs:
                sortie.append([composante[0], *c['position'], c['voxels']])
                niveaux_sortie.append(K)
                parents.append(n)
            journal.append({'parent': n, 'K': K, 'nb_coeurs': len(coeurs),
                            'x': float(composante[1]), 'y': float(composante[2]),
                            'z': float(composante[3]), 'voxels': int(composante[4])})

    return (np.array(sortie, dtype=np.float32).reshape(-1, 5), np.array(niveaux_sortie),
            np.array(parents, dtype=int), journal)

