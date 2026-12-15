# -*- coding: utf-8 -*-

"""
Filename: dynamique_bacteries.py

Description:
Dynamique des bacteries d'un film holographique, a partir des localisations de HoloTracker
Locate: liaison par HoloTracker Link (code_link/processor.py, trackpy), lissage leger des
trajectoires, puis mesures de mouvement. Sert a caler le modele de mouvement des films
simules (HOLOGRAM_DATA/SIMULATION/REPLAY FILM REF, genere par Simu-Bacteria-Holograms/SIMU_FILM_REF).

Unites: micrometres et IMAGES. La cadence du film n'est pas connue ici: toutes les vitesses
sont en um/image, les coefficients de diffusion en um^2/image.

Etapes:
  1. Link: memes fonctions que l'application (load_localisation_csv, link_df,
     build_trajectory_table), rayon de recherche 5 um sur chaque axe, memoire 3 images
     (reglages enregistres de l'application), longueur minimale LONGUEUR_MIN points.
  1b. Trajectoires fantomes: LOCATE detecte souvent une meme bacterie une seconde fois, a la
     meme position XY et a ~5,5 um en Z (maximum secondaire du critere de focus selon l'axe).
     Deux trajectoires qui se suivent a decalage constant (|dxy| < 1 um, 4 < |dz| < 7,5 um,
     ecart-type du decalage < 1 um sur au moins 10 images communes) sont une bacterie et son
     fantome: la trajectoire de plus petit nombre de voxels median est retiree.
  2. Lissage: regression locale du second degre sur +/- DEMI_FENETRE images, en temps reel
     (les trous laisses par la memoire de Link sont toleres). Donne la position lissee et la
     vitesse (la derivee du polynome) en chaque point.
  3. Par trajectoire, sur les positions BRUTES: MSD(tau) en XY et en Z, ajuste par
     MSD = v^2 tau^2 + 2 d D tau + 2 d sigma^2 (d = 2 en XY, 1 en Z, tau = 1 a TAU_MAX):
     vitesse dirigee v, diffusion D, bruit de localisation sigma. Le lissage biaiserait D
     (il correle les pas successifs): il ne sert qu'aux vitesses et aux directions.
  4. Nageuses: deplacement dirige sur TAU_CRITERE images plus grand que deux fois le
     deplacement diffusif, en 3D: v tau > 2 sqrt(2 (2 D_xy + D_z) tau).
  5. Population: part de nageuses, vitesses et inclinaison de nage (angle a l'axe Z),
     diffusion des non-nageuses, persistance de la direction de nage (autocorrelation de la
     direction de la vitesse lissee, ajustee par A exp(-2 D_r tau): D_r, diffusion de
     rotation), angles de virage, repartition en Z, densite, plus proche voisine.
  6. Rotation des nageuses: leur inclinaison reste a peu pres fixe le long d'une trajectoire,
     c'est l'azimut de la nage qui tourne (boucles). Par nageuse, l'azimut de la vitesse lissee
     (deroule) est ajuste par une droite: pente omega (rotation reguliere, deg/image, signee) et
     residus, dont le deplacement quadratique moyen sur tau = 2 DEMI_FENETRE + 1 a 20 images
     donne la diffusion azimutale D_theta (rad^2/image). Points retenus: vitesse horizontale
     lissee d'au moins V_XY_MIN_AZIMUT (en dessous, l'azimut est indefini).

Sorties (dans le repertoire de sortie):
    TRAJECTORIES_link.csv        table de HoloTracker Link (colonne TRAJECTORY NUMBER)
    trajectoires_lissees.csv     points lisses: traj, t, x, y, z, vx, vy, vz (um, um/image)
    par_trajectoire.csv          une ligne par trajectoire
    modele_dynamique.json        parametres du modele de mouvement, lus par le generateur
    *.png                        figures

Usage:
    python report_bacteria_dynamics/dynamique_bacteries.py
    python report_bacteria_dynamics/dynamique_bacteries.py <localisations.csv> <sortie>

Author: Simon BECKER
License: GNU General Public License v3.0
"""

import argparse
import functools
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import nnls, curve_fit
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
sys.path.insert(0, RACINE)
from code_link import processor          # noqa: E402
if processor.TRACKPY_AVAILABLE:
    processor.tp.quiet()                 # pas de journal image par image

LOCALISATIONS = os.path.join(RACINE, "HOLOGRAM_DATA", "REEL", "bacteria 1", "result_local_MAD_CCL.csv")

# --- Link: reglages enregistres de l'application (code_link/last_params_link.json) ---
RAYON_M = (5e-6, 5e-6, 5e-6)
MEMOIRE = 3
LONGUEUR_MIN = 20            # l'application en porte 50: trop pour garder les nageuses, qui
                             # traversent le champ en quelques dizaines d'images
ADAPTATIF_ARRET_M = 1e-6    # repli si trackpy refuse un sous-reseau trop gros (voir lier)
LIEN_ADAPTATIF = False

# --- analyse ---
DEMI_FENETRE = 3             # lissage sur 7 images
TAU_MAX = 10                 # ajustement du MSD
TAU_CRITERE = 10             # critere nageuse
TAU_PERSISTANCE = 30
V_XY_MIN_AZIMUT = 0.2        # um/image
CHAMP_UM = 1024 * 7.0 / 40.0  # 179,2 um


def lier(chemin_loc, sortie):
    """HoloTracker Link sur le CSV de localisation; renvoie les points lies (um)."""
    orig = pd.read_csv(chemin_loc)
    df = processor.load_localisation_csv(chemin_loc)
    global LIEN_ADAPTATIF
    try:
        traj = processor.link_df(df, RAYON_M, MEMOIRE, LONGUEUR_MIN)
    except processor.tp.SubnetOversizeException:
        # Film trop dense par endroits pour le lieur numba de trackpy (> 9 candidates par
        # point). Repli documente de trackpy: le rayon n'est reduit (x 0,95 par pas, jusqu'a
        # ADAPTATIF_ARRET_M) que dans les sous-reseaux trop charges; ailleurs il reste a 5 um.
        # processor.link_df n'expose pas l'option: on la lui passe par tp.link.
        lien = processor.tp.link
        processor.tp.link = functools.partial(lien, adaptive_stop=ADAPTATIF_ARRET_M,
                                              adaptive_step=0.95)
        try:
            traj = processor.link_df(df, RAYON_M, MEMOIRE, LONGUEUR_MIN)
        finally:
            processor.tp.link = lien
        LIEN_ADAPTATIF = True
    table, n = processor.build_trajectory_table(orig, traj)
    table.to_csv(os.path.join(sortie, "TRAJECTORIES_link.csv"), index=False)
    d = table[table["TRAJECTORY NUMBER"] >= 0].copy()
    d["traj"] = d["TRAJECTORY NUMBER"].astype(int)
    d["t"] = d["HOLOGRAM NUMBER"].astype(int)
    d["voxels"] = d["NUMBER OF VOXEL"]
    for c in "XYZ":
        d[c.lower()] = d["{} POSITION (m)".format(c)] * 1e6
    return orig, d.sort_values(["traj", "t"])[["traj", "t", "x", "y", "z", "voxels"]].reset_index(drop=True)


def fantomes(points):
    """Paires (bacterie, fantome) de trajectoires a decalage constant d'environ 5,5 um en Z.

    Candidates: paires de trajectoires dont des points d'une meme image sont a moins de 1 um
    en XY et a 4 - 7,5 um en Z, dans au moins 10 images (un arbre par image: comparer toutes
    les paires de trajectoires serait trop long sur un film de plusieurs milliers d'images)."""
    par_traj = {k: g.set_index("t") for k, g in points.groupby("traj")}
    compte = {}
    for _, g in points.groupby("t"):
        P, k = g[["x", "y"]].to_numpy(), g.traj.to_numpy()
        z = g.z.to_numpy()
        for i, j in cKDTree(P).query_pairs(1.0):
            if 4.0 < abs(z[i] - z[j]) < 7.5:
                c = (min(k[i], k[j]), max(k[i], k[j]))
                compte[c] = compte.get(c, 0) + 1
    paires = []
    for (a, b), n in compte.items():
        if n >= 10:
            A, B = par_traj[a], par_traj[b]
            communs = A.index.intersection(B.index)
            if len(communs) < 10:
                continue
            D = B.loc[communs, ["x", "y", "z"]] - A.loc[communs, ["x", "y", "z"]]
            dxy, dz = np.hypot(D.x, D.y).median(), D.z.abs().median()
            if dxy < 1.0 and 4.0 < dz < 7.5 and D.std().max() < 1.0:
                va, vb = A.voxels.median(), B.voxels.median()
                paires.append((a, b) if va >= vb else (b, a))
    return paires


def lisser(t, P, w=DEMI_FENETRE):
    """Regression locale du second degre: positions lissees et vitesses (par image)."""
    Ps, V = np.full_like(P, np.nan), np.full_like(P, np.nan)
    for i, ti in enumerate(t):
        sel = np.abs(t - ti) <= w
        if sel.sum() < 4:
            continue
        dt = (t[sel] - ti).astype(float)
        A = np.stack([np.ones_like(dt), dt, dt ** 2], 1)
        coef, *_ = np.linalg.lstsq(A, P[sel], rcond=None)
        Ps[i], V[i] = coef[0], coef[1]
    return Ps, V


def msd(t, P, taus):
    """MSD par axe (n_tau, 3) aux temps entiers t (trous toleres)."""
    pos = {int(a): i for i, a in enumerate(t)}
    out = np.full((len(taus), 3), np.nan)
    for k, tau in enumerate(taus):
        d = [P[pos[a + tau]] - P[i] for a, i in pos.items() if a + tau in pos]
        if len(d) >= 3:
            out[k] = (np.asarray(d) ** 2).mean(axis=0)
    return out


def ajuster_msd(taus, m, d):
    """MSD = v^2 tau^2 + 2 d D tau + 2 d sigma^2, coefficients positifs: (v, D, sigma)."""
    ok = np.isfinite(m)
    if ok.sum() < 3:
        return np.nan, np.nan, np.nan
    A = np.stack([taus[ok] ** 2, 2 * d * taus[ok], np.full(ok.sum(), 2.0 * d)], 1)
    c, _ = nnls(A, m[ok])
    return np.sqrt(c[0]), c[1], np.sqrt(c[2])


def analyser(points):
    taus = np.arange(1, TAU_MAX + 1)
    lignes, lisses = [], []
    for k, g in points.groupby("traj"):
        t = g.t.to_numpy()
        P = g[["x", "y", "z"]].to_numpy()
        Ps, V = lisser(t, P)
        m = msd(t, P, taus)
        v_xy, D_xy, s_xy = ajuster_msd(taus, m[:, 0] + m[:, 1], 2)
        v_z, D_z, s_z = ajuster_msd(taus, m[:, 2], 1)
        vit = np.linalg.norm(V, axis=1)
        lignes.append(dict(traj=k, n=len(t), t0=t.min(), t1=t.max(), z_moyen=P[:, 2].mean(),
                           v_xy=v_xy, D_xy=D_xy, sigma_xy=s_xy, v_z=v_z, D_z=D_z, sigma_z=s_z,
                           vitesse_lissee_mediane=np.nanmedian(vit)))
        lisses.append(pd.DataFrame(dict(traj=k, t=t, x=Ps[:, 0], y=Ps[:, 1], z=Ps[:, 2],
                                        vx=V[:, 0], vy=V[:, 1], vz=V[:, 2])))
    par = pd.DataFrame(lignes)
    par["v"] = np.hypot(par.v_xy, par.v_z)
    par["inclinaison_deg"] = np.degrees(np.arctan2(par.v_xy, par.v_z))     # angle a l'axe Z
    deplacement_diffusif = 2 * np.sqrt(2 * (2 * par.D_xy + par.D_z) * TAU_CRITERE)
    par["nageuse"] = par.v * TAU_CRITERE > deplacement_diffusif
    return par, pd.concat(lisses, ignore_index=True)


def persistance(lisses, nageuses):
    """<cos(angle entre v(t) et v(t + tau))> sur les nageuses, tau = 1 a TAU_PERSISTANCE."""
    c = {tau: [] for tau in range(1, TAU_PERSISTANCE + 1)}
    for k, g in lisses[lisses.traj.isin(nageuses)].groupby("traj"):
        g = g.dropna()
        u = g[["vx", "vy", "vz"]].to_numpy()
        u = u / np.linalg.norm(u, axis=1, keepdims=True)
        pos = {int(a): i for i, a in enumerate(g.t)}
        for tau in c:
            c[tau] += [float(u[i] @ u[pos[a + tau]]) for a, i in pos.items() if a + tau in pos]
    taus = np.array([tau for tau in c if len(c[tau]) >= 20])
    moy = np.array([np.mean(c[tau]) for tau in taus])
    nb = np.array([len(c[tau]) for tau in taus])
    # au-dela de 2 x DEMI_FENETRE, les vitesses lissees ne partagent plus de points
    sel = taus > 2 * DEMI_FENETRE
    (A, Dr), _ = curve_fit(lambda x, a, d: a * np.exp(-2 * d * x), taus[sel], moy[sel], p0=(1.0, 0.01),
                           bounds=([0, 0], [2, 1]))
    return taus, moy, nb, A, Dr


def rotation_azimutale(lisses, nageuses):
    """Par nageuse: omega (deg/image, signe) et D_theta (rad^2/image), voir l'etape 6."""
    out = {}
    taus = np.arange(2 * DEMI_FENETRE + 1, 21)
    for k, g in lisses[lisses.traj.isin(nageuses)].groupby("traj"):
        g = g.dropna()
        g = g[np.hypot(g.vx, g.vy) >= V_XY_MIN_AZIMUT]
        if len(g) < 15:
            continue
        t = g.t.to_numpy().astype(float)
        th = np.unwrap(np.arctan2(g.vy.to_numpy(), g.vx.to_numpy()))
        w, a = np.polyfit(t, th, 1)
        r = th - (a + w * t)
        pos = {int(x): i for i, x in enumerate(t)}
        m = [np.mean([(r[pos[x + tau]] - r[i]) ** 2 for x, i in pos.items() if x + tau in pos] or [np.nan])
             for tau in taus]
        m = np.asarray(m)
        ok = np.isfinite(m)
        D = np.polyfit(taus[ok], m[ok], 1)[0] / 2 if ok.sum() >= 3 else np.nan
        out[k] = (np.degrees(w), max(D, 0.0) if np.isfinite(D) else np.nan)
    return out


def virages(lisses, nageuses, k=5):
    """Angles (deg) entre deplacements lisses successifs de k images, nageuses."""
    a = []
    for _, g in lisses[lisses.traj.isin(nageuses)].groupby("traj"):
        g = g.dropna().set_index("t")
        P = g[["x", "y", "z"]]
        for t in g.index:
            if t + 2 * k in g.index and t + k in g.index:
                d1 = P.loc[t + k].to_numpy() - P.loc[t].to_numpy()
                d2 = P.loc[t + 2 * k].to_numpy() - P.loc[t + k].to_numpy()
                n1, n2 = np.linalg.norm(d1), np.linalg.norm(d2)
                if n1 > 0 and n2 > 0:
                    a.append(np.degrees(np.arccos(np.clip(d1 @ d2 / (n1 * n2), -1, 1))))
    return np.asarray(a)


def plus_proche_voisine(orig):
    """Distance (um) de chaque detection a sa plus proche voisine, dans la meme image."""
    d = []
    for _, g in orig.groupby("HOLOGRAM NUMBER"):
        P = g[["X POSITION (m)", "Y POSITION (m)", "Z POSITION (m)"]].to_numpy() * 1e6
        if len(P) > 1:
            d.append(cKDTree(P).query(P, k=2)[0][:, 1])
    return np.concatenate(d)


def figures(sortie, par, lisses, pers, ang, points, orig, nn):
    nag = par[par.nageuse]
    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    a = ax[0, 0]
    for _, g in lisses.groupby("traj"):
        a.plot(g.x, g.y, lw=0.8, color="#eb6834" if par.set_index("traj").nageuse[g.traj.iloc[0]] else "#2a78d6")
    a.set(xlim=(0, CHAMP_UM), ylim=(CHAMP_UM, 0), aspect="equal", xlabel="X (um)", ylabel="Y (um)",
          title="trajectoires lissees (orange: nageuses)")
    a = ax[0, 1]
    a.hist([par[~par.nageuse].v, nag.v], bins=25, stacked=True, color=["#2a78d6", "#eb6834"],
           label=["non nageuses", "nageuses"])
    a.set(xlabel="vitesse dirigee v du MSD (um/image)", ylabel="trajectoires", title="vitesse de nage")
    a.legend()
    a = ax[0, 2]
    a.hist(nag.inclinaison_deg, bins=np.arange(0, 91, 10), color="#eb6834")
    a.set(xlabel="angle de la direction de nage a l'axe Z (deg)", ylabel="nageuses",
          title="inclinaison de nage (isotrope: 50 % au-dela de 60 deg)")
    a = ax[1, 0]
    taus, moy, nb, A, Dr = pers
    a.plot(taus, moy, "o", ms=4, color="#eb6834", label="mesure (nageuses)")
    x = np.linspace(1, taus.max(), 100)
    a.plot(x, A * np.exp(-2 * Dr * x), "k-", lw=1, label="A exp(-2 D_r tau), D_r = {:.4f} rad2/image".format(Dr))
    a.axvline(2 * DEMI_FENETRE, color="0.6", ls=":", lw=1)
    a.set(xlabel="tau (images)", ylabel="<cos>", ylim=(0, 1.05), title="persistance de la direction de nage")
    a.legend()
    a = ax[1, 1]
    a.hist(ang, bins=np.arange(0, 181, 10), color="#eb6834")
    a.set(xlabel="angle de virage sur 5 images (deg)", ylabel="occurrences", title="virages (nageuses)")
    a = ax[1, 2]
    a.hist(orig["Z POSITION (m)"] * 1e6, bins=60, color="0.7", label="toutes les detections")
    a.hist(points.z, bins=60, color="#2a78d6", alpha=0.8, label="points des trajectoires")
    a.set(xlabel="Z (um)", ylabel="points", title="repartition en Z")
    a.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(sortie, "dynamique.png"), dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    ax[0].hist(par.n, bins=np.linspace(0, par.n.max() + 1, 41), color="#2a78d6")
    ax[0].set(xlabel="points par trajectoire", ylabel="trajectoires", title="longueur des trajectoires")
    nm = par[~par.nageuse]
    ax[1].hist([nm.D_xy, nm.D_z], bins=np.linspace(0, max(0.05, np.nanpercentile(nm.D_z, 95)), 25),
               label=["D_xy", "D_z"], color=["#2a78d6", "#1baf7a"])
    ax[1].set(xlabel="D (um2/image)", ylabel="trajectoires", title="diffusion des non-nageuses")
    ax[1].legend()
    ax[2].hist(nn, bins=np.linspace(0, 40, 41), color="0.5")
    ax[2].set(xlabel="distance a la plus proche detection (um)", ylabel="detections",
              title="plus proche voisine")
    fig.tight_layout()
    fig.savefig(os.path.join(sortie, "trajectoires_diffusion.png"), dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("localisations", nargs="?", default=LOCALISATIONS)
    ap.add_argument("sortie", nargs="?", default=os.path.join(ICI, "resultats_film_REF"))
    args = ap.parse_args()
    os.makedirs(args.sortie, exist_ok=True)

    orig, points = lier(args.localisations, args.sortie)
    paires_fantomes = fantomes(points)
    retirees = sorted({f for _, f in paires_fantomes})
    pd.DataFrame(paires_fantomes, columns=["bacterie", "fantome"]).to_csv(
        os.path.join(args.sortie, "trajectoires_fantomes.csv"), index=False)
    n_avant = points.traj.nunique()
    points = points[~points.traj.isin(retirees)]
    par, lisses = analyser(points)
    par.to_csv(os.path.join(args.sortie, "par_trajectoire.csv"), index=False)
    lisses.to_csv(os.path.join(args.sortie, "trajectoires_lissees.csv"), index=False)
    nageuses = par.traj[par.nageuse].to_numpy()
    pers = persistance(lisses, nageuses)
    rot = rotation_azimutale(lisses, nageuses)
    par["omega_deg_par_image"] = par.traj.map(lambda k: rot.get(k, (np.nan, np.nan))[0])
    par["D_theta_rad2_par_image"] = par.traj.map(lambda k: rot.get(k, (np.nan, np.nan))[1])
    par.to_csv(os.path.join(args.sortie, "par_trajectoire.csv"), index=False)
    ang = virages(lisses, nageuses)
    nn = plus_proche_voisine(orig)
    figures(args.sortie, par, lisses, pers, ang, points, orig, nn)

    nag, nm = par[par.nageuse], par[~par.nageuse]
    n_images = int(orig["HOLOGRAM NUMBER"].nunique())
    par_image = points.groupby("t").size()
    det_image = orig.groupby("HOLOGRAM NUMBER").size()
    taus, moy, nb, A, Dr = pers
    q = lambda s: dict(mediane=float(np.nanmedian(s)), p10=float(np.nanpercentile(s, 10)),
                       p90=float(np.nanpercentile(s, 90)))
    modele = {
        "source": os.path.abspath(args.localisations),
        "unites": "um et images (cadence inconnue)",
        "link": dict(rayon_um=[r * 1e6 for r in RAYON_M], memoire=MEMOIRE, longueur_min=LONGUEUR_MIN,
                     rayon_adaptatif_jusqu_a_um=ADAPTATIF_ARRET_M * 1e6 if LIEN_ADAPTATIF else None),
        "lissage": "regression locale du second degre sur +/- {} images".format(DEMI_FENETRE),
        "images": n_images,
        "detections_par_image": q(det_image),
        "points_lies_par_image": q(par_image),
        "trajectoires_fantomes_retirees": len(retirees),
        "trajectoires_avant_retrait": int(n_avant),
        "trajectoires": int(len(par)),
        "nageuses": int(par.nageuse.sum()),
        "fraction_nageuses_trajectoires": float(par.nageuse.mean()),
        "fraction_nageuses_points": float(par[par.nageuse].n.sum() / par.n.sum()),
        "vitesse_nage_um_par_image": q(nag.v),
        "inclinaison_nage_deg": q(nag.inclinaison_deg),
        "fraction_nage_au_dela_60deg": float((nag.inclinaison_deg > 60).mean()) if len(nag) else None,
        "nageuses_vitesse_inclinaison": [[float(v), float(i)] for v, i in zip(nag.v, nag.inclinaison_deg)],
        # une ligne par nageuse dont l'azimut est mesurable: v (um/image), inclinaison (deg),
        # omega (deg/image), D_theta (rad^2/image); le generateur les tire ensemble
        "nageuses_v_inclinaison_omega_Dtheta": [[float(v), float(i), float(w), float(d)] for v, i, w, d in
                                                zip(nag.v, nag.inclinaison_deg, nag.omega_deg_par_image,
                                                    nag.D_theta_rad2_par_image)
                                                if np.isfinite(w) and np.isfinite(d)],
        "omega_abs_deg_par_image": q(nag.omega_deg_par_image.abs().dropna()),
        "fraction_omega_positif": float((nag.omega_deg_par_image.dropna() > 0).mean()),
        "D_theta_rad2_par_image": q(nag.D_theta_rad2_par_image.dropna()),
        "nageuses_D_xy_um2_par_image": q(nag.D_xy),
        "nageuses_D_z_um2_par_image": q(nag.D_z),
        "D_r_rad2_par_image": float(Dr),
        "persistance_amplitude": float(A),
        "persistance_cos": {int(a): float(b) for a, b in zip(taus, moy)},
        "virage_5_images_deg": q(ang) if len(ang) else None,
        "non_nageuses_D_xy_um2_par_image": q(nm.D_xy),
        "non_nageuses_D_z_um2_par_image": q(nm.D_z),
        "bruit_localisation_um": dict(sigma_xy=float(np.nanmedian(par.sigma_xy)),
                                      sigma_z=float(np.nanmedian(par.sigma_z))),
        "z_detections_um": dict(p1=float(np.percentile(orig["Z POSITION (m)"] * 1e6, 1)),
                                p99=float(np.percentile(orig["Z POSITION (m)"] * 1e6, 99))),
        "z_trajectoires_um": dict(p1=float(np.percentile(points.z, 1)), p5=float(np.percentile(points.z, 5)),
                                  mediane=float(np.median(points.z)), p95=float(np.percentile(points.z, 95)),
                                  p99=float(np.percentile(points.z, 99))),
        "z_trajectoires_histogramme": dict(zip(["bords", "effectifs"], [
            np.histogram(points.z, bins=np.arange(0, 125, 5))[1].tolist(),
            np.histogram(points.z, bins=np.arange(0, 125, 5))[0].tolist()])),
        "plus_proche_voisine_um": q(nn),
    }
    with open(os.path.join(args.sortie, "modele_dynamique.json"), "w", encoding="utf-8") as f:
        json.dump(modele, f, indent=2, ensure_ascii=False)
    resume = {k: v for k, v in modele.items() if k not in ("nageuses_vitesse_inclinaison", "persistance_cos",
                                                            "z_trajectoires_histogramme")}
    print(json.dumps(resume, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
