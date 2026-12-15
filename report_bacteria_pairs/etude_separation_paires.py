# -*- coding: utf-8 -*-

"""
Filename: etude_separation_paires.py

Description:
Separation de deux objets proches: a partir de quelle distance HOLOTRACKER Locate detecte-t-il
deux bacteries (ou deux billes) voisines comme deux objets ?

Jeux simules (Simu-Bacteria-Holograms, verite terrain connue), une seule paire par hologramme,
au centre de l'image a Z = 50 um du capteur, axe de la paire dans le plan XZ:

    HOLOGRAM_DATA/SIMULATION/BACTERIA_PAIRS   batonnets 1,5 x 0,8 um, quatre classes d'orientation
                                    (couchees_perpendiculaires, couchees_axe_X, debout, aleatoires)
    HOLOGRAM_DATA/SIMULATION/SPHERE_PAIRS_D08_n1.354   (jeu "SPHERE_PAIRS_D08")
                                    billes de 0,8 um, l'epaisseur d'une bacterie, meme
                                    indice 1,354 (classe "billes_08"): l'objet isotrope de
                                    reference de l'article, sans effet d'orientation

    angle de la paire alpha: 0 deg (selon X, laterale) a 90 deg (selon Z, axiale), pas de 15 deg
    distance centre a centre d: 0,8 a 20 um, 10 hologrammes par cas
    temoins SINGLE/: un objet seul

Le protocole est celui des README_HOLOTRACKER.md des deux jeux (section 4).

Reglages: ceux de l'article, fixes une fois pour tout le jeu (le pipeline du GUI, celui de
code_locate/script_localisation_pipeline_local_MAD_CCL.py):
    volume de 200 plans de 0,5 um depuis le capteur (0 a 100 um), pixel 7 um, x40, 660 nm
    filtre spectral passe-haut seul, rayon 15 pixels
    critere de focus SUM_OF_VARIANCE, sum_size = 9
    seuil local MAD, mailles 64 x 64 x 25 voxels, K = 25
    CCL3D en connexite 26, barycentre pondere de chaque composante

Mesure (GPU), pour chaque hologramme:
  1. hologramme divise par sa moyenne (fond uniforme, pas d'hologramme de reference);
  2. volume de module, puis volume de focus en place, comme le GUI;
  3. seuil local MAD, CCL3D, barycentres: toutes les detections sont gardees;
  4. temoins SINGLE seulement: largeur a mi-hauteur de la reponse de focus en X, Y et Z,
     sur des profils passant par le maximum.

Classement (sans GPU, a partir des detections):
  1. composantes de moins de --min-voxels voxels ignorees (defaut 0: aucune, comme le GUI);
  2. on garde les detections dans une boite de +-15 um autour du milieu de la paire, les
     autres sont des fausses detections;
  3. paire resolue si la boite contient exactement 2 detections, et si l'affectation de cout
     minimal place chaque detection du cote de son objet par rapport au plan mediateur de
     la paire, a moins de 3 um en XY et 5 um en Z de lui. Sinon: 0, 1 (fusion),
     2 mal placees, >2 (fragmentation).
     Temoin SINGLE: detecte si une detection de la boite est a moins de 3 / 5 um de l'objet;
     fragmente si la boite en contient plusieurs.

Distance entre surfaces: a d egal, deux batonnets bout a bout sont bien plus proches que deux
batonnets cote a cote. On calcule donc aussi l'ecart entre les surfaces des deux objets:
    billes:     d - diametre
    batonnets:  distance entre les deux axes (segments) - epaisseur
Un batonnet de longueur L et d'epaisseur t est un cylindre a bouts hemispheriques: son axe
est le segment de longueur L - t centre sur la bacterie, de direction
(sin phi cos theta, sin phi sin theta, cos phi).

Sorties de la mesure, dans report_bacteria_pairs/resultats_K<K>[_<focus>][_billes08][_rep<N>]/
(_billes08 quand le jeu SPHERE_PAIRS_D08 est traite):
    index_traite.csv                 les lignes des index.csv traitees (deux jeux)
    detections.csv                   une ligne par detection: position (m), voxels
    largeurs_single.csv              largeurs a mi-hauteur des temoins

Sorties du classement, dans le meme repertoire (ou min_voxels_<n>/ avec --min-voxels):
    mesures.csv                      une ligne par hologramme: categorie, erreurs, largeurs
    taux_resolution.csv              une ligne par (classe, alpha, d): taux et intervalle
    d50_d90.csv                      une ligne par (classe, alpha)
    temoins_single.csv               une ligne par classe
    taux_resolution_vs_d.png         une courbe par alpha, un panneau par classe
    taux_resolution_vs_surfaces.png  idem, en fonction de la distance entre surfaces
    d50_d90_vs_alpha.png             une courbe par classe
    repartition_detections.png       0 / 1 / 2 resolue / 2 mal placees / >2, par classe et alpha
    biais_attraction.png             distance mesuree - d, pour les paires resolues
    aleatoires_orientation.png       classe aleatoire selon l'angle entre les deux axes

Usage:
    python report_bacteria_pairs/etude_separation_paires.py
    python report_bacteria_pairs/etude_separation_paires.py --K 15
    python report_bacteria_pairs/etude_separation_paires.py --echantillon 40   (essai rapide)
    python report_bacteria_pairs/etude_separation_paires.py --sans-mesure
        (refait le classement et les graphes a partir des CSV, sans GPU)
    python report_bacteria_pairs/etude_separation_paires.py --sans-mesure --min-voxels 200
    python report_bacteria_pairs/etude_separation_paires.py --jeux BACTERIA_PAIRS \
        --repetitions 2 --focus TENEGRAD --K 10
        (comparaison des criteres de focus, chacun a son K, sur les 2 premieres repetitions)

Author: Simon BECKER
mail: simon.becker@univ-lorraine.fr

License: GNU General Public License v3.0
"""

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
from PIL import Image

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
sys.path.insert(0, os.path.join(RACINE, "code_locate"))
sys.path.insert(0, os.path.join(RACINE, "utils"))

# Les reductions CuPy passent sinon par CUB, que nvcc doit compiler, et nvcc ne compile pas
# sur la machine de developpement (voir CLAUDE.md). A fixer avant l'import de cupy.
os.environ["CUPY_ACCELERATORS"] = ""

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import style_figures as sf                  # traces et marqueurs lisibles en noir et blanc

# --- jeux simules -----------------------------------------------------------------------
JEUX = {
    "BACTERIA_PAIRS": os.path.join(RACINE, "HOLOGRAM_DATA", "SIMULATION", "BACTERIA_PAIRS"),
    "SPHERE_PAIRS_D08": os.path.join(RACINE, "HOLOGRAM_DATA", "SIMULATION",
                                     "SPHERE_PAIRS_D08_n1.354"),
    # paires tirees au hasard (axe et orientations), 30 par distance: lu par
    # etude_paires_aleatoires.py, qui reutilise mesure() et classement() d'ici
    "BACTERIA_PAIRS_ALEATOIRES": os.path.join(RACINE, "HOLOGRAM_DATA", "SIMULATION",
                                              "BACTERIA_PAIRS_ALEATOIRES"),
}
CLASSES = ("couchees_perpendiculaires", "couchees_axe_X", "debout", "aleatoires", "billes",
           "billes_08")
LONGUEUR_BACTERIE, EPAISSEUR_BACTERIE = 1.5e-6, 0.8e-6
# classe et diametre des billes de chaque jeu de billes. "billes" (2 um, jeu SPHERE_PAIRS
# supprime le 2026-12-12) ne sert plus qu'a relire les anciens resultats.
CLASSE_BILLES = {"SPHERE_PAIRS_D08": "billes_08"}
DIAMETRE_BILLES = {"billes": 2.0e-6, "billes_08": 0.8e-6}

# --- optique et volume: verifies contre le fichier de parametres de chaque simulation ---
NB_PIX = 1024
PIX_SIZE = 7e-6
MAGNIFICATION = 40.0
WAVELENGTH = 660e-9
INDEX_MEDIUM = 1.33
DX = PIX_SIZE / MAGNIFICATION               # 0,175 um au plan objet
NB_PLANE, DZ, DISTANCE_INI = 200, 0.5e-6, 0.0

# --- reglages de l'article ----------------------------------------------------------------
PASSE_HAUT, PASSE_BAS = 15, 0               # 0 = pas de passe-bas
SUM_SIZE = 9
FOCUS_DEFAUT = "SUM_OF_VARIANCE"            # celui du GUI
FOCUS_COMPARES = ("SUM_OF_VARIANCE", "SUM_OF_GRADIENT", "SUM_OF_INTENSITY", "TENEGRAD",
                  "SUM_OF_LAPLACIAN")
MAILLE_XY, MAILLE_Z = 64, 25
K_DEFAUT = 25.0
CONNECTIVITE = 26

# --- criteres du protocole ----------------------------------------------------------------
BOITE = 15e-6                               # demi-cote de la boite autour de la paire
TOL_XY, TOL_Z = 3e-6, 5e-6                  # detection -> objet
CATEGORIES = ("0", "1 (fusion)", "2 resolue", "2 mal placees", ">2")
COULEURS_CATEGORIES = ("#bdbdbd", "#f47230", "#00b894", "#d63384", "#257de0")


# --- lecture ------------------------------------------------------------------------------
def lire_index(jeu):
    """index.csv du jeu, avec une colonne 'classe' commune aux deux jeux."""
    index = pd.read_csv(os.path.join(JEUX[jeu], "index.csv"))
    index["jeu"] = jeu
    if "orientation" in index:
        index["classe"] = index["orientation"]
    else:
        index["classe"] = CLASSE_BILLES[jeu]
    index["single"] = index["case"].str.endswith("SINGLE")
    return index


def lire_hologramme(chemin):
    """Hologramme simule, en float32, depuis son .bmp 8 bits (colonne hologram_bmp de index.csv).

    Les .npy flottants ont ete supprimes le 2026-12-15 pour que les donnees tiennent dans git.
    Le simulateur etire chaque .bmp sur 0-255 (un gain et un decalage par image): sans effet
    sur la detection, puisque l'hologramme est divise par sa moyenne, que le passe-haut retire
    le decalage et que le seuil comme les barycentres ignorent le gain.
    """
    return np.asarray(Image.open(chemin), dtype=np.float32)


def verifie_optique(jeu, case):
    """Refuse une simulation dont l'optique differe des constantes ci-dessus."""
    dossier = os.path.join(JEUX[jeu], case)
    fichier = [f for f in os.listdir(dossier) if f.startswith("parameters_simu")][0]
    p = json.load(open(os.path.join(dossier, fichier)))
    for cle, attendu in (("pix_size", PIX_SIZE), ("grossissement", MAGNIFICATION),
                         ("wavelength", WAVELENGTH), ("index_milieu", INDEX_MEDIUM),
                         ("holo_size_xy", NB_PIX), ("distance_volume_camera", 0.0)):
        if not np.isclose(float(p[cle]), attendu, rtol=1e-6, atol=1e-12):
            raise ValueError("{} : {} = {} dans la simulation, {} ici".format(
                dossier, cle, p[cle], attendu))


def positions_vraies(ligne):
    """Positions vraies (1 ou 2 objets) en metres, X colonnes, Y lignes, Z depuis le capteur."""
    b1 = np.array([ligne.x1_m, ligne.y1_m, ligne.z1_m])
    if ligne.single:
        return [b1]
    return [b1, np.array([ligne.x2_m, ligne.y2_m, ligne.z2_m])]


# --- distance entre surfaces --------------------------------------------------------------
def axe_batonnet(centre, theta_deg, phi_deg, nb_points=201):
    """Points regulierement espaces sur l'axe (segment de longueur L - t) d'un batonnet."""
    theta, phi = np.radians(theta_deg), np.radians(phi_deg)
    direction = np.array([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta),
                          np.cos(phi)])
    demi = 0.5 * (LONGUEUR_BACTERIE - EPAISSEUR_BACTERIE)
    s = np.linspace(-demi, demi, nb_points)
    return centre[None, :] + s[:, None] * direction[None, :]


def distance_surfaces(ligne):
    """Ecart entre les surfaces des deux objets (m). 201 points par axe: precision 2 nm."""
    if ligne.classe in DIAMETRE_BILLES:
        return ligne.d_um * 1e-6 - DIAMETRE_BILLES[ligne.classe]
    b1, b2 = positions_vraies(ligne)
    a1 = axe_batonnet(b1, ligne.theta1_deg, ligne.phi1_deg)
    a2 = axe_batonnet(b2, ligne.theta2_deg, ligne.phi2_deg)
    distance_axes = np.min(np.linalg.norm(a1[:, None, :] - a2[None, :, :], axis=2))
    return distance_axes - EPAISSEUR_BACTERIE


def angle_entre_axes(ligne):
    """Angle entre les axes des deux batonnets, de 0 (paralleles) a 90 deg."""
    def direction(theta_deg, phi_deg):
        theta, phi = np.radians(theta_deg), np.radians(phi_deg)
        return np.array([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta),
                         np.cos(phi)])
    c = abs(np.dot(direction(ligne.theta1_deg, ligne.phi1_deg),
                   direction(ligne.theta2_deg, ligne.phi2_deg)))
    return np.degrees(np.arccos(min(c, 1.0)))


# --- classement d'un hologramme -----------------------------------------------------------
def proche(detection, objet):
    """Vrai si la detection est dans la tolerance 3 um en XY, 5 um en Z autour de l'objet."""
    e = detection - objet
    return np.hypot(e[0], e[1]) <= TOL_XY and abs(e[2]) <= TOL_Z


def classe_paire(boite, b1, b2):
    """Categorie d'une paire et, si elle est resolue, les deux detections dans l'ordre (b1, b2).

    boite: detections (n, 3) dans la boite. L'affectation de cout minimal, entre deux
    detections et deux objets, est l'une des deux permutations.
    """
    n = len(boite)
    if n == 0:
        return "0", None
    if n == 1:
        return "1 (fusion)", None
    if n > 2:
        return ">2", None
    meilleure = min(itertools.permutations(range(2)),
                    key=lambda p: (np.linalg.norm(boite[p[0]] - b1)
                                   + np.linalg.norm(boite[p[1]] - b2)))
    d1, d2 = boite[meilleure[0]], boite[meilleure[1]]
    milieu, axe = 0.5 * (b1 + b2), b2 - b1
    # du bon cote du plan mediateur: b1 est du cote negatif de l'axe, b2 du cote positif
    bon_cote = np.dot(d1 - milieu, axe) < 0 and np.dot(d2 - milieu, axe) > 0
    if bon_cote and proche(d1, b1) and proche(d2, b2):
        return "2 resolue", (d1, d2)
    return "2 mal placees", None


# --- largeur a mi-hauteur de la reponse d'un objet seul ------------------------------------
def largeur_mi_hauteur(profil, pas):
    """Largeur a mi-hauteur d'un profil (fond deja retire) autour de son maximum, interpolee."""
    i = int(np.argmax(profil))
    demi = 0.5 * profil[i]
    gauche = i
    while gauche > 0 and profil[gauche - 1] >= demi:
        gauche -= 1
    droite = i
    while droite < len(profil) - 1 and profil[droite + 1] >= demi:
        droite += 1
    if gauche == 0 or droite == len(profil) - 1:
        return np.nan                       # le profil ne redescend pas: largeur inconnue
    # interpolation lineaire des deux passages a mi-hauteur
    xg = gauche - (profil[gauche] - demi) / (profil[gauche] - profil[gauche - 1])
    xd = droite + (profil[droite] - demi) / (profil[droite] - profil[droite + 1])
    return (xd - xg) * pas


def largeurs_reponse(d_focus, objet):
    """Largeurs a mi-hauteur en X, Y, Z (m) de la reponse de focus d'un objet seul.

    Le maximum est cherche a moins de 3 um en XY et 5 um en Z de l'objet; les profils
    passent par ce maximum, sur toute la longueur du volume; le fond est la mediane du
    volume (un plan sur 5 suffit, il est presque vide).
    """
    import cupy as cp
    fond = float(cp.median(d_focus[::5]))
    ix, iy, iz = int(objet[0] / DX), int(objet[1] / DX), int((objet[2] - DISTANCE_INI) / DZ)
    rx, rz = int(TOL_XY / DX), int(TOL_Z / DZ)
    z0, y0, x0 = max(iz - rz, 0), max(iy - rx, 0), max(ix - rx, 0)
    autour = cp.asnumpy(d_focus[z0:iz + rz + 1, y0:iy + rx + 1, x0:ix + rx + 1])
    kz, ky, kx = np.unravel_index(np.argmax(autour), autour.shape)
    kz, ky, kx = kz + z0, ky + y0, kx + x0
    profil_x = cp.asnumpy(d_focus[kz, ky, :]) - fond
    profil_y = cp.asnumpy(d_focus[kz, :, kx]) - fond
    profil_z = cp.asnumpy(d_focus[:, ky, kx]) - fond
    return (largeur_mi_hauteur(profil_x, DX), largeur_mi_hauteur(profil_y, DX),
            largeur_mi_hauteur(profil_z, DZ))


# --- mesure (GPU) -------------------------------------------------------------------------
def mesure(index, K, nom_focus, passe_bas=PASSE_BAS):
    """Toutes les detections de chaque hologramme, et les largeurs de reponse des temoins.

    passe_bas: rayon du filtre passe-bas en pixels du spectre (0 = aucun, comme l'article).

    Le classement se fait ensuite sans GPU (classement()), a partir de ces detections: on
    peut ainsi rejouer l'analyse avec un filtre de taille des composantes (--min-voxels).
    """
    import cupy as cp
    import focus
    import propagation as propag
    from focus import Focus_type
    from CCL3D import CCA_CUDA_float, CCL3D, calc_threshold_local, mailles_fond_mad, \
        type_threshold

    bufs = [cp.zeros((NB_PIX, NB_PIX), dtype=t) for t in
            (cp.complex64,) * 3 + (cp.float32,) + (cp.complex64,) * 2]
    d_volume = cp.zeros((NB_PLANE, NB_PIX, NB_PIX), dtype=cp.float32)
    d_binaire = cp.zeros((NB_PLANE, NB_PIX, NB_PIX), dtype=cp.bool_)

    for jeu, case in index[["jeu", "case"]].drop_duplicates().itertuples(index=False):
        verifie_optique(jeu, case)

    detections, largeurs = [], []
    debut = time.perf_counter()
    for i, ligne in enumerate(index.itertuples(index=False)):
        # 1. hologramme nettoye
        h = lire_hologramme(os.path.join(JEUX[ligne.jeu], ligne.hologram_bmp))
        h_net = h / h.mean()

        # 2. volume de module, puis volume de focus en place
        propag.volume_propag_angular_spectrum_to_module(
            cp.asarray(h_net), *bufs, d_volume, WAVELENGTH / INDEX_MEDIUM, MAGNIFICATION,
            PIX_SIZE, NB_PIX, NB_PIX, DISTANCE_INI, DZ, NB_PLANE, PASSE_HAUT, passe_bas)
        focus.focus(d_volume, d_volume, SUM_SIZE, Focus_type[nom_focus])

        # 3. seuil local MAD, CCL3D, barycentres
        infos = mailles_fond_mad(d_volume, K, MAILLE_XY, MAILLE_Z)
        d_seuil, _ = calc_threshold_local(d_volume, K, MAILLE_XY, MAILLE_Z, infos=infos)
        d_labels, nb = CCL3D(d_binaire, d_volume, type_threshold.THRESHOLD, d_seuil,
                             CONNECTIVITE)
        del d_seuil
        if nb > 0:
            f = CCA_CUDA_float(d_labels, d_volume, nb, 1, NB_PIX, NB_PIX, NB_PLANE, DX, DX,
                               DZ, z_offset=DISTANCE_INI)
            for p in f:
                detections.append(dict(jeu=ligne.jeu, case=ligne.case, rep=ligne.rep,
                                       x_m=float(p[1]), y_m=float(p[2]), z_m=float(p[3]),
                                       voxels=int(p[4])))
        del d_labels

        # 4. temoins seulement: largeurs a mi-hauteur de la reponse de focus
        if ligne.single:
            lx, ly, lz = largeurs_reponse(d_volume, positions_vraies(ligne)[0])
            largeurs.append(dict(jeu=ligne.jeu, case=ligne.case, rep=ligne.rep,
                                 fwhm_x_um=lx * 1e6, fwhm_y_um=ly * 1e6, fwhm_z_um=lz * 1e6))

        cp.get_default_memory_pool().free_all_blocks()
        if (i + 1) % 100 == 0 or i + 1 == len(index):
            ecoule = time.perf_counter() - debut
            print("   {} / {} hologrammes, {:.2f} s par hologramme, reste {:.0f} min".format(
                i + 1, len(index), ecoule / (i + 1),
                ecoule / (i + 1) * (len(index) - i - 1) / 60), flush=True)
    # colonnes explicites: un jeu sans temoins (SPHERE_PAIRS_D08 reduit le 2026-12-15) donne
    # une table de largeurs vide, que le classement doit pouvoir indexer
    return (pd.DataFrame(detections, columns=["jeu", "case", "rep", "x_m", "y_m", "z_m", "voxels"]),
            pd.DataFrame(largeurs, columns=["jeu", "case", "rep",
                                            "fwhm_x_um", "fwhm_y_um", "fwhm_z_um"]))


# --- classement (sans GPU) ----------------------------------------------------------------
def classement(index, detections, largeurs, min_voxels):
    """Une ligne par hologramme: detections dans la boite, categorie, erreurs.

    min_voxels: les composantes plus petites sont ignorees (0 = aucune, comme le GUI).
    """
    detections = detections[detections.voxels >= min_voxels]
    par_holo = {cle: g for cle, g in detections.groupby(["jeu", "case", "rep"])}
    largeurs = largeurs.set_index(["jeu", "case", "rep"])
    vide = pd.DataFrame(columns=["x_m", "y_m", "z_m", "voxels"])

    mesures = []
    for ligne in index.itertuples(index=False):
        cle = (ligne.jeu, ligne.case, ligne.rep)
        g = par_holo.get(cle, vide)
        det = g[["x_m", "y_m", "z_m"]].to_numpy(dtype=float)
        voxels = g["voxels"].to_numpy(dtype=int)

        # boite autour du milieu de la paire
        objets = positions_vraies(ligne)
        milieu = np.mean(objets, axis=0)
        dans = np.all(np.abs(det - milieu) < BOITE, axis=1)
        boite, voxels_boite = det[dans], voxels[dans]

        m = dict(jeu=ligne.jeu, case=ligne.case, classe=ligne.classe, single=ligne.single,
                 angle_deg=ligne.angle_deg, d_um=ligne.d_um, rep=ligne.rep,
                 n_boite=len(boite), n_hors=int((~dans).sum()))
        if ligne.single:
            m["detecte"] = any(proche(p, objets[0]) for p in boite)
            if len(boite):
                k = np.argmin(np.linalg.norm(boite - objets[0], axis=1))
                e = boite[k] - objets[0]
                m.update(ex_um=e[0] * 1e6, ey_um=e[1] * 1e6, ez_um=e[2] * 1e6,
                         voxels=int(voxels_boite[k]))
            m.update(largeurs.loc[cle].to_dict())
        else:
            categorie, paire = classe_paire(boite, *objets)
            m["categorie"] = categorie
            m["surfaces_um"] = distance_surfaces(ligne) * 1e6
            if ligne.classe == "aleatoires":
                m["angle_axes_deg"] = angle_entre_axes(ligne)
            if paire is not None:
                e1, e2 = paire[0] - objets[0], paire[1] - objets[1]
                m.update(e1x_um=e1[0] * 1e6, e1y_um=e1[1] * 1e6, e1z_um=e1[2] * 1e6,
                         e2x_um=e2[0] * 1e6, e2y_um=e2[1] * 1e6, e2z_um=e2[2] * 1e6,
                         d_mesuree_um=np.linalg.norm(paire[1] - paire[0]) * 1e6)
            if categorie == "1 (fusion)":
                e = boite[0] - milieu
                m.update(fusion_dx_um=e[0] * 1e6, fusion_dy_um=e[1] * 1e6,
                         fusion_dz_um=e[2] * 1e6, voxels=int(voxels_boite[0]))
        mesures.append(m)
    return pd.DataFrame(mesures)


# --- analyse ------------------------------------------------------------------------------
def intervalle_wilson(succes, n, z=1.96):
    """Intervalle de confiance a 95 % d'une proportion (Wilson), juste meme a 0/10 ou 10/10."""
    if n == 0:
        return np.nan, np.nan
    p = succes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    demi = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - demi, centre + demi


def taux_resolution(paires, colonne_d="d_um"):
    """Une ligne par (classe, alpha, d): nombre de paires, de resolues, taux et intervalle."""
    lignes = []
    for (classe, angle, d), g in paires.groupby(["classe", "angle_deg", colonne_d]):
        n, r = len(g), int((g.categorie == "2 resolue").sum())
        bas, haut = intervalle_wilson(r, n)
        ligne = dict(classe=classe, angle_deg=angle, d_um=d, n=n, resolues=r, taux=r / n,
                     ic_bas=bas, ic_haut=haut)
        ligne["surfaces_um"] = g.surfaces_um.mean()
        for c in CATEGORIES:
            ligne["part " + c] = (g.categorie == c).mean()
        lignes.append(ligne)
    return pd.DataFrame(lignes)


def distance_au_niveau(d, taux, niveau):
    """Plus petite distance au-dela de laquelle le taux reste >= niveau, interpolee.

    Rend (distance, borne): borne = "<=" si le taux depasse deja le niveau a la plus petite
    distance generee (la vraie valeur est plus petite), "" sinon, ">" s'il ne l'atteint jamais.
    """
    d, taux = np.asarray(d), np.asarray(taux)
    ordre = np.argsort(d)
    d, taux = d[ordre], taux[ordre]
    sous = np.nonzero(taux < niveau)[0]
    if len(sous) == 0:
        return d[0], "<="
    k = sous[-1]                            # dernier point sous le niveau
    if k == len(d) - 1:
        return d[-1], ">"
    # interpolation lineaire entre d[k] (sous le niveau) et d[k + 1] (au-dessus)
    t = (niveau - taux[k]) / (taux[k + 1] - taux[k])
    return d[k] + t * (d[k + 1] - d[k]), ""


def tableau_d50_d90(taux):
    lignes = []
    for (classe, angle), g in taux.groupby(["classe", "angle_deg"]):
        ligne = dict(classe=classe, angle_deg=angle, d_min_genere_um=g.d_um.min())
        for niveau in (0.5, 0.9):
            nom = "d{:.0f}".format(100 * niveau)
            ligne[nom + "_um"], ligne[nom + "_borne"] = distance_au_niveau(g.d_um, g.taux,
                                                                          niveau)
            s, _ = distance_au_niveau(g.surfaces_um, g.taux, niveau)
            ligne[nom + "_surfaces_um"] = s
        lignes.append(ligne)
    return pd.DataFrame(lignes)


def tableau_temoins(singles):
    if singles.empty:                       # jeu sans temoins SINGLE
        return pd.DataFrame()
    lignes = []
    for classe, g in singles.groupby("classe"):
        lignes.append(dict(
            classe=classe, n=len(g), detectes=int(g.detecte.sum()),
            fragmentes=int((g.n_boite > 1).sum()), fausses_hors_boite=int(g.n_hors.sum()),
            ex_moy_um=g.ex_um.mean(), ey_moy_um=g.ey_um.mean(), ez_moy_um=g.ez_um.mean(),
            ex_std_um=g.ex_um.std(), ey_std_um=g.ey_um.std(), ez_std_um=g.ez_um.std(),
            voxels=g.voxels.median(), fwhm_x_um=g.fwhm_x_um.median(),
            fwhm_y_um=g.fwhm_y_um.median(), fwhm_z_um=g.fwhm_z_um.median()))
    return pd.DataFrame(lignes).set_index("classe").reindex(
        [c for c in CLASSES if c in set(singles.classe)]).reset_index()


# --- graphes ------------------------------------------------------------------------------
def style_graphes():
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
                         "axes.edgecolor": "#9c9c9c", "font.size": 10})


def couleurs_angles(angles):
    """Une couleur par angle de paire, du bleu (0 deg, lateral) au rouge (90 deg, axial)."""
    return dict(zip(angles, plt.cm.coolwarm(np.linspace(0, 1, len(angles)))))


def graphe_taux(taux, colonne_x, titre_x, nom, sortie, titre):
    classes = [c for c in CLASSES if c in set(taux.classe)]
    angles = sorted(taux.angle_deg.unique())
    couleurs = couleurs_angles(angles)
    fig, axes = plt.subplots(1, len(classes), figsize=(4.2 * len(classes), 4.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, classe in zip(axes, classes):
        for angle in angles:
            g = taux[(taux.classe == classe) & (taux.angle_deg == angle)].sort_values(colonne_x)
            if len(g) == 0:
                continue
            ax.errorbar(g[colonne_x], g.taux, yerr=[g.taux - g.ic_bas, g.ic_haut - g.taux],
                        color=couleurs[angle], marker="o", markersize=3.5, linewidth=1.3,
                        elinewidth=0.6, capsize=0, label="{:.0f} deg".format(angle))
        ax.set_xscale("log")
        ax.set_xlabel(titre_x)
        ax.set_title(classe, fontsize=10)
        ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel("part des paires resolues")
    axes[0].legend(title="angle alpha", fontsize=8, title_fontsize=8, frameon=False,
                   loc="lower right")
    fig.suptitle(titre, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(sortie, nom), dpi=150)
    plt.close(fig)


def graphe_d50_d90(d5090, sortie, titre):
    classes = [c for c in CLASSES if c in set(d5090.classe)]
    # une couleur, un trace et un marqueur par classe, lisibles en noir et blanc; le
    # triangle est reserve aux niveaux jamais atteints
    styles = {classe: dict(color=sf.COULEURS[i % len(sf.COULEURS)],
                           linestyle=sf.TRAITS[i % len(sf.TRAITS)], marker=marqueur)
              for i, (classe, marqueur) in enumerate(zip(CLASSES, ("o", "s", "D", "v", "P", "X")))}
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for j, niveau in enumerate(("d50", "d90")):
        for i, (suffixe, titre_y) in enumerate(((
                "_um", "center-to-center distance (µm)"),
                ("_surfaces_um", "surface-to-surface distance (µm)"))):
            ax = axes[i, j]
            for classe in classes:
                g = d5090[d5090.classe == classe].sort_values("angle_deg")
                st = styles[classe]
                ax.plot(g.angle_deg, g[niveau + suffixe], **st, markersize=5, linewidth=1.5,
                        label=sf.NOMS_CLASSES[classe])
                # marqueur creux: le taux depasse deja le niveau a la plus petite distance
                borne = g[niveau + "_borne"] == "<="
                ax.plot(g.angle_deg[borne], g[niveau + suffixe][borne],
                        **dict(sf.creux(st), linestyle="none", markersize=9))
                # triangle: niveau jamais atteint, meme a la plus grande distance
                jamais = g[niveau + "_borne"] == ">"
                ax.plot(g.angle_deg[jamais], g[niveau + suffixe][jamais],
                        **dict(sf.creux(st), linestyle="none", marker="^", markersize=10))
            ax.set_ylim(bottom=0)
            ax.set_ylabel(titre_y)
            ax.set_title("$d_{{{}}}$: {} % of the pairs resolved".format(niveau[1:], niveau[1:]))
            ax.set_xticks(range(0, 91, 15))
    for ax in axes[1]:
        ax.set_xlabel(r"pair angle $\alpha$ (°): 0 = lateral along x, 90 = axial along z")
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle(titre + "\nopen marker: level already reached at the smallest simulated "
                 "distance (upper bound); triangle: never reached (lower bound)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(sortie, "d50_d90_vs_alpha.png"), dpi=150)
    plt.close(fig)


def graphe_repartition(taux, sortie, titre):
    classes = [c for c in CLASSES if c in set(taux.classe)]
    angles = sorted(taux.angle_deg.unique())
    fig, axes = plt.subplots(len(classes), len(angles),
                             figsize=(2.3 * len(angles), 1.9 * len(classes)),
                             sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    for i, classe in enumerate(classes):
        for j, angle in enumerate(angles):
            ax = axes[i, j]
            g = taux[(taux.classe == classe) & (taux.angle_deg == angle)].sort_values("d_um")
            bas = np.zeros(len(g))
            # barres de largeur egale, une par distance, etiquetees par d
            x = np.arange(len(g))
            for c, coul in zip(CATEGORIES, COULEURS_CATEGORIES):
                ax.bar(x, g["part " + c], bottom=bas, width=0.9, color=coul,
                       label=c if (i, j) == (0, 0) else None)
                bas += g["part " + c].to_numpy()
            ax.set_xticks(x[::3])
            ax.set_xticklabels(["{:g}".format(v) for v in g.d_um.to_numpy()[::3]],
                               fontsize=6.5)
            ax.grid(False)
            if i == 0:
                ax.set_title("alpha = {:.0f} deg".format(angle), fontsize=9)
            if j == 0:
                ax.set_ylabel(classe.replace("_", "\n", 1), fontsize=7.5)
            if i == len(classes) - 1:
                ax.set_xlabel("d (um)", fontsize=8)
    fig.legend(loc="upper center", ncol=len(CATEGORIES), fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(titre, fontsize=9, y=0.965)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(sortie, "repartition_detections.png"), dpi=150)
    plt.close(fig)


def graphe_biais(paires, sortie, titre):
    resolues = paires[paires.categorie == "2 resolue"]
    classes = [c for c in CLASSES if c in set(paires.classe)]
    angles = sorted(paires.angle_deg.unique())
    couleurs = couleurs_angles(angles)
    fig, axes = plt.subplots(1, len(classes), figsize=(4.2 * len(classes), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, classe in zip(axes, classes):
        for angle in angles:
            g = resolues[(resolues.classe == classe) & (resolues.angle_deg == angle)]
            m = (g.d_mesuree_um - g.d_um).groupby(g.d_um).agg(["median", "count"])
            m = m[m["count"] >= 3]          # au moins 3 paires resolues sur 10
            if len(m):
                ax.plot(m.index, m["median"], color=couleurs[angle], marker="o",
                        markersize=3.5, linewidth=1.3, label="{:.0f} deg".format(angle))
        ax.axhline(0, color="#9c9c9c", linewidth=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("d (um)")
        ax.set_title(classe, fontsize=10)
    axes[0].set_ylabel("distance mesuree - d (um), mediane")
    axes[0].legend(title="angle alpha", fontsize=8, title_fontsize=8, frameon=False)
    fig.suptitle(titre + " - paires resolues (au moins 3 sur 10); negatif = attraction",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(sortie, "biais_attraction.png"), dpi=150)
    plt.close(fig)


def graphe_aleatoires(paires, sortie, titre):
    a = paires[paires.classe == "aleatoires"].copy()
    if len(a) == 0:
        return
    a["groupe"] = pd.cut(a.angle_axes_deg, [0, 30, 60, 90.001], right=False,
                         labels=["axes quasi paralleles (< 30 deg)", "30 a 60 deg",
                                 "axes quasi perpendiculaires (> 60 deg)"])
    a["resolue"] = a.categorie == "2 resolue"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, (colonne, titre_x) in zip(axes, (("d_um", "d centre a centre (um)"),
                                             ("surfaces_um", "distance entre surfaces (um)"))):
        for groupe, coul in zip(a.groupe.cat.categories, ("#257de0", "#00b894", "#d63384")):
            g = a[a.groupe == groupe]
            if colonne == "d_um":
                x = g.d_um
            else:                           # classes de distance entre surfaces
                bornes = np.array([-0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 20])
                x = pd.cut(g.surfaces_um, bornes).apply(lambda c: c.mid).astype(float)
            m = g.resolue.groupby(x).agg(["mean", "count"])
            m = m[m["count"] >= 5]
            ax.plot(m.index, m["mean"], color=coul, marker="o", markersize=4, linewidth=1.4,
                    label="{} ({} paires)".format(groupe, len(g)))
        ax.set_xscale("symlog" if colonne == "surfaces_um" else "log", **(
            {"linthresh": 0.5} if colonne == "surfaces_um" else {}))
        ax.set_xlabel(titre_x)
        ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel("part des paires resolues (tous angles alpha)")
    axes[0].legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle(titre + " - classe aleatoire, selon l'angle entre les axes des deux "
                 "bacteries", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(sortie, "aleatoires_orientation.png"), dpi=150)
    plt.close(fig)


# --- programme principal ------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("--K", type=float, default=K_DEFAUT,
                        help="facteur du seuil local MAD (defaut 25, celui de l'article)")
    parser.add_argument("--jeux", nargs="+", default=["BACTERIA_PAIRS"],
                        choices=list(JEUX),
                        help="jeux a traiter (defaut: BACTERIA_PAIRS)")
    parser.add_argument("--echantillon", type=int, default=0,
                        help="essai: ne traiter que N hologrammes tires au hasard par jeu, "
                             "plus les temoins")
    parser.add_argument("--focus", default=FOCUS_DEFAUT, choices=FOCUS_COMPARES,
                        help="critere de focus (defaut SUM_OF_VARIANCE, celui du GUI)")
    parser.add_argument("--repetitions", type=int, default=0,
                        help="ne garder que les N premieres repetitions de chaque cas; "
                             "les temoins restent tous")
    parser.add_argument("--min-voxels", type=int, default=0,
                        help="ignorer les composantes plus petites (defaut 0, comme le GUI); "
                             "se combine avec --sans-mesure")
    parser.add_argument("--sans-mesure", action="store_true",
                        help="refait analyse et graphes depuis les CSV, sans GPU")
    a = parser.parse_args()

    racine_sortie = os.path.join(ICI, "resultats_K{:g}".format(a.K)
                                 + ("_" + a.focus if a.focus != FOCUS_DEFAUT else "")
                                 + ("_billes08" if "SPHERE_PAIRS_D08" in a.jeux else "")
                                 + ("_rep{}".format(a.repetitions) if a.repetitions else "")
                                 + ("_essai{}".format(a.echantillon) if a.echantillon else ""))
    # le classement depend de --min-voxels, pas la mesure: un sous-repertoire par filtre
    sortie = (racine_sortie if a.min_voxels == 0 else
              os.path.join(racine_sortie, "min_voxels_{}".format(a.min_voxels)))
    os.makedirs(sortie, exist_ok=True)
    # titres des figures en anglais, comme la publication
    titre = "local MAD K = {:g}, {} s = {}, high-pass {}".format(
        a.K, sf.NOMS_FOCUS[a.focus], SUM_SIZE, PASSE_HAUT)
    if a.min_voxels:
        titre += ", components >= {} voxels".format(a.min_voxels)

    fichier_index = os.path.join(racine_sortie, "index_traite.csv")
    fichier_detections = os.path.join(racine_sortie, "detections.csv")
    fichier_largeurs = os.path.join(racine_sortie, "largeurs_single.csv")
    if a.sans_mesure:
        index = pd.read_csv(fichier_index)
        detections = pd.read_csv(fichier_detections)
        largeurs = pd.read_csv(fichier_largeurs)
    else:
        index = pd.concat([lire_index(j) for j in a.jeux], ignore_index=True)
        if a.repetitions:
            # les N premieres repetitions de chaque cas; les temoins SINGLE restent tous
            rang = index.groupby("case").rep.rank(method="first")
            index = index[index.single | (rang <= a.repetitions)].reset_index(drop=True)
        if a.echantillon:
            tires = index[~index.single].groupby("jeu", group_keys=False).apply(
                lambda g: g.sample(min(a.echantillon, len(g)), random_state=0))
            index = pd.concat([index[index.single], tires], ignore_index=True)
        print("{} hologrammes, {}".format(len(index), titre), flush=True)
        detections, largeurs = mesure(index, a.K, a.focus)
        index.to_csv(fichier_index, index=False)
        detections.to_csv(fichier_detections, index=False)
        largeurs.to_csv(fichier_largeurs, index=False)

    mesures = classement(index, detections, largeurs, a.min_voxels)
    mesures.to_csv(os.path.join(sortie, "mesures.csv"), index=False)

    singles = mesures[mesures.single]
    paires = mesures[~mesures.single]

    temoins = tableau_temoins(singles)
    temoins.to_csv(os.path.join(sortie, "temoins_single.csv"), index=False)
    print("\nTemoins SINGLE (un objet seul, 10 hologrammes par classe)")
    print(temoins.round(3).to_string(index=False))

    taux = taux_resolution(paires)
    taux.to_csv(os.path.join(sortie, "taux_resolution.csv"), index=False)
    d5090 = tableau_d50_d90(taux)
    d5090.to_csv(os.path.join(sortie, "d50_d90.csv"), index=False)
    print("\nd50 et d90 (um), centre a centre puis entre surfaces; '<=' : deja atteint a la "
          "plus petite distance generee")
    for _, l in d5090.iterrows():
        print("   {:<26} alpha {:>3.0f}  d50 {:>2}{:6.2f} ({:5.2f})   d90 {:>2}{:6.2f} "
              "({:5.2f})".format(l.classe, l.angle_deg, l.d50_borne, l.d50_um,
                                 l.d50_surfaces_um, l.d90_borne, l.d90_um,
                                 l.d90_surfaces_um))

    print("\nFausses detections hors de la boite: {} sur {} hologrammes".format(
        int(mesures.n_hors.sum()), len(mesures)))
    print("Repartition des categories, toutes paires:")
    print(paires.groupby("classe").categorie.value_counts().unstack(fill_value=0)
          .reindex(columns=list(CATEGORIES), fill_value=0).to_string())

    # paires fusionnees: taille de la composante, rapportee a celle d'un objet seul
    fusions = paires[paires.categorie == "1 (fusion)"]
    if len(fusions) and not temoins.empty:      # sans temoins, pas d'objet seul de reference
        ref = temoins.set_index("classe").voxels
        rapport = fusions.voxels / fusions.classe.map(ref)
        print("\nPaires fusionnees: voxels de la composante / voxels d'un objet seul "
              "(mediane), par classe et alpha")
        print(rapport.groupby([fusions.classe, fusions.angle_deg]).median().unstack()
              .round(2).to_string())

    style_graphes()
    graphe_taux(taux, "d_um", "d centre a centre (um)", "taux_resolution_vs_d.png", sortie,
                "Paires resolues selon la distance centre a centre - " + titre)
    graphe_taux(taux.assign(surfaces_um=taux.surfaces_um.clip(lower=0.02)), "surfaces_um",
                "distance entre surfaces (um, contact ramene a 0,02)",
                "taux_resolution_vs_surfaces.png", sortie,
                "Paires resolues selon la distance entre surfaces - " + titre)
    graphe_d50_d90(d5090, sortie, titre)
    graphe_repartition(taux, sortie, "Nombre de detections dans la boite - " + titre)
    graphe_biais(paires, sortie, "Biais d'attraction - " + titre)
    graphe_aleatoires(paires, sortie, titre)
    print("\nresultats dans {}".format(sortie))
    return 0


if __name__ == "__main__":
    sys.exit(main())
