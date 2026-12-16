# -*- coding: utf-8 -*-

"""
Filename: statistiques_dynamique.py

Description:
Statistiques de nage des bacteries, celles dont un generateur de trajectoires NOUVELLES a besoin
(au lieu de rejouer ou de deplacer des trajectoires reelles).

Entree: une table de extraire_trajectoires.py (traj, t, x, y, z en um, nageuse). Unites: um et
images (la cadence du film n'est pas connue).

Ce qui est mesure:
  population   part de nageuses (trajectoires et points), bacteries par image, concentration,
               distribution en Z de chaque classe (les parois du capillaire sont vers 3 et 107 um)
  nageuses     vitesse (par trajectoire, et ses fluctuations le long d'une trajectoire),
               persistance de la direction (D_r), angle tourne d'une image a l'autre,
               virages francs (direction qui change de plus de 90 deg en 5 images): frequence,
               angle, vitesse pendant le virage; rectitude (distance en ligne droite / chemin)
               sur 10, 25, 50 images; inclinaison du deplacement selon la distance a la paroi;
               ondulation (ecart des positions brutes a la trajectoire lissee, perpendiculaire
               a la nage, au-dela du bruit de localisation)
  non-nageuses MSD en XY et en Z, d'ou D et bruit de localisation sigma par trajectoire; derive;
               queue des pas (sauts)

Sorties dans report_bacteria_dynamics/statistiques/<source>/: modele_statistique.json (toutes les
grandeurs, lisibles par un generateur), par_trajectoire.csv, virages.csv, statistiques.png.

Usage:
    python report_bacteria_dynamics/statistiques_dynamique.py replay
    python report_bacteria_dynamics/statistiques_dynamique.py film_REF_2

Author: Simon BECKER
License: GNU General Public License v3.0
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(ICI), "utils"))
import style_figures as sf                  # traits et marqueurs lisibles en noir et blanc

DOSSIER = os.path.join(ICI, "statistiques")

# --- geometrie du film ---
CHAMP_UM = 1024 * 0.175                     # 179,2 um de cote
PAROIS_UM = (3.0, 107.0)                    # parois du capillaire (RAPPORT.md, section 3)

# --- reglages de l'analyse ---
V_DIRECTION = 0.3       # um/image: en dessous, la direction de nage n'est pas definie (comme le replay)
FENETRE_VIRAGE = 5      # images: un virage est un changement de direction sur cette duree...
ANGLE_VIRAGE = 90.0     # ... de plus de cet angle (deg)
LAGS_MSD = np.arange(1, 11)                 # images
LAGS_DIRECTION = np.arange(1, 31)           # images
DEMI_LISSAGE = 3        # images: lissage du second degre, le meme que pour les nageuses


# =========================================================================================
# outils
# =========================================================================================
def segments_continus(d):
    """Morceaux d'images consecutives d'une trajectoire (les trous ont ete combles, mais une
    trajectoire peut avoir des trous dans la source film_REF_2)."""
    coupures = np.nonzero(np.diff(d.t.to_numpy()) != 1)[0] + 1
    return np.split(np.arange(len(d)), coupures)


def lisser_second_degre(y, demi):
    """Regression locale du second degre sur +/- demi images (celle des nageuses)."""
    n = len(y)
    out = np.full(n, np.nan)
    for i in range(n):
        a, b = max(0, i - demi), min(n, i + demi + 1)
        if b - a < 3:
            continue
        x = np.arange(a, b) - i
        out[i] = np.polyfit(x, y[a:b], 2)[-1]
    return out


def quantiles(v, qs=(0.1, 0.25, 0.5, 0.75, 0.9)):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {}
    return {"p{:g}".format(100 * q): float(np.quantile(v, q)) for q in qs} | {"n": int(len(v))}


def angle_deg(u, w):
    """Angle (deg) entre deux tableaux de vecteurs unitaires, ligne par ligne."""
    return np.degrees(np.arccos(np.clip((u * w).sum(axis=1), -1, 1)))


def distance_paroi(z):
    return np.minimum(np.abs(z - PAROIS_UM[0]), np.abs(PAROIS_UM[1] - z))


# =========================================================================================
# nageuses
# =========================================================================================
def analyse_nageuses(T):
    """Une ligne par trajectoire de nageuse, les pas image par image, les virages."""
    par_traj, pas, virages = [], [], []
    for k, d in T[T.nageuse].groupby("traj"):
        d = d.sort_values("t").reset_index(drop=True)
        for seg in segments_continus(d):
            if len(seg) < 2 * FENETRE_VIRAGE + 2:
                continue
            s = d.iloc[seg]
            P = s[["x", "y", "z"]].to_numpy()
            V = np.diff(P, axis=0)                          # deplacement d'une image a la suivante
            v = np.linalg.norm(V, axis=1)
            ok = v > V_DIRECTION
            U = V / np.maximum(v, 1e-12)[:, None]
            zmil = 0.5 * (P[1:, 2] + P[:-1, 2])
            for i in range(len(V)):
                pas.append(dict(traj=k, t=int(s.t.iloc[i]), v=v[i], vz=V[i, 2], z=zmil[i],
                                ux=U[i, 0], uy=U[i, 1], uz=U[i, 2], dirige=bool(ok[i])))

            # virages francs: direction a t et a t + FENETRE_VIRAGE, les deux bien definies
            L = FENETRE_VIRAGE
            a = np.full(len(V), np.nan)
            both = ok[:-L] & ok[L:]
            a[:-L][both] = angle_deg(U[:-L][both], U[L:][both])
            dedans = np.nan_to_num(a) > ANGLE_VIRAGE
            # un virage = une suite d'images consecutives au-dessus du seuil; on garde son max
            i = 0
            while i < len(dedans):
                if dedans[i]:
                    j = i
                    while j + 1 < len(dedans) and dedans[j + 1]:
                        j += 1
                    m = i + int(np.nanargmax(a[i:j + 1]))
                    autour = v[max(0, m - 2):min(len(v), m + L + 3)]
                    virages.append(dict(traj=k, t=int(s.t.iloc[m]), angle_deg=float(a[m]),
                                        v_avant=float(np.median(v[max(0, m - 5):m + 1])),
                                        v_min_pendant=float(autour.min()),
                                        z=float(P[m, 2])))
                    i = j + 1
                else:
                    i += 1

            # rectitude: distance en ligne droite / chemin parcouru, sur L images
            chemin = np.concatenate([[0], np.cumsum(v)])
            rect = {}
            for Lr in (10, 25, 50):
                if len(P) > Lr:
                    net = np.linalg.norm(P[Lr:] - P[:-Lr], axis=1)
                    parc = chemin[Lr:] - chemin[:-Lr]
                    rect[Lr] = float(np.median(net / np.maximum(parc, 1e-12)))
            par_traj.append(dict(traj=k, images=len(s), v_mediane=float(np.median(v)),
                                 v_cv=float(np.std(v) / np.mean(v)),
                                 z_median=float(np.median(P[:, 2])),
                                 **{"rectitude_{}".format(Lr): r for Lr, r in rect.items()}))
    return pd.DataFrame(par_traj), pd.DataFrame(pas), pd.DataFrame(virages)


def persistance(pas):
    """<u(t).u(t+tau)> en fonction de tau, sur les pas a direction definie; D_r par ajustement
    de A exp(-2 D_r tau) (diffusion de rotation en 3D) sur tau = 5..30. La correlation chute
    d'abord vite (tau < 5, bruit residuel de la direction: c'est A < 1), puis decroit lentement:
    seule cette pente mesure la persistance. Les virages francs y contribuent aussi."""
    correl = {}
    for tau in LAGS_DIRECTION:
        valeurs = []
        for _, d in pas.groupby("traj"):
            d = d.set_index("t")
            u = d[["ux", "uy", "uz"]]
            ok = d.dirige
            w = u.shift(-tau)
            m = ok & ok.shift(-tau, fill_value=False) & (d.index.to_series().shift(-tau) == d.index + tau)
            if m.any():
                valeurs.append((u[m].to_numpy() * w[m].to_numpy()).sum(axis=1))
        correl[int(tau)] = float(np.mean(np.concatenate(valeurs))) if valeurs else np.nan
    tau = np.array([t for t in LAGS_DIRECTION if t >= 5], dtype=float)
    c = np.array([correl[int(t)] for t in tau])
    ok = c > 0
    pente, origine = np.polyfit(tau[ok], np.log(c[ok]), 1)
    return correl, float(-pente / 2), float(np.exp(origine))


def fluctuation_vitesse(pas):
    """Temps de correlation des fluctuations de vitesse le long d'une trajectoire (1/e)."""
    c = []
    for tau in range(0, 21):
        valeurs = []
        for _, d in pas.groupby("traj"):
            v = d.v.to_numpy()
            if len(v) <= tau + 5:
                continue
            f = (v - v.mean()) / max(v.std(), 1e-12)
            valeurs.append(np.mean(f[:len(f) - tau] * f[tau:]))
        c.append(float(np.mean(valeurs)))
    c = np.array(c)
    sous = np.nonzero(c < np.exp(-1))[0]
    return c.tolist(), (int(sous[0]) if len(sous) else None)


def ondulation(T, pas_ok):
    """Ecart des positions brutes (Link) a la trajectoire lissee, perpendiculaire a la nage dans
    le plan XY, compare au meme ecart chez les non-nageuses (bruit de localisation seul).
    Ne se mesure que si les positions brutes sont la (source film_REF_2)."""
    if "xb" not in T:
        return None
    # nageuses: residu brut - lisse, projete sur la perpendiculaire a la nage dans le plan XY
    perp = []
    for k, d in T[T.nageuse].groupby("traj"):
        d = d.sort_values("t")
        r = d[["xb", "yb"]].to_numpy() - d[["x", "y"]].to_numpy()
        u = np.gradient(d[["x", "y"]].to_numpy(), axis=0)
        n = np.linalg.norm(u, axis=1)
        ok = (n > V_DIRECTION) & np.all(np.isfinite(r), axis=1)
        nperp = np.stack([-u[:, 1], u[:, 0]], axis=1) / np.maximum(n, 1e-12)[:, None]
        perp.append((r * nperp).sum(axis=1)[ok])
    perp = np.concatenate(perp)
    # non-nageuses: residu brut - (meme lissage), sur X et Y
    bruit = []
    for k, d in T[~T.nageuse].groupby("traj"):
        d = d.sort_values("t")
        for c in ("x", "y"):
            y = d[c].to_numpy()
            bruit.append(y - lisser_second_degre(y, DEMI_LISSAGE))
    bruit = np.concatenate(bruit)
    bruit = bruit[np.isfinite(bruit)]
    rms_n, rms_b = float(np.sqrt(np.mean(perp ** 2))), float(np.sqrt(np.mean(bruit ** 2)))
    amplitude = float(np.sqrt(max(rms_n ** 2 - rms_b ** 2, 0.0)))
    return dict(rms_perpendiculaire_nageuses_um=rms_n, rms_bruit_non_nageuses_um=rms_b,
                amplitude_rms_ondulation_um=amplitude, points=int(len(perp)),
                note="residu brut - lissage +/- 3 images: ne voit que l'ondulation de periode "
                     "inferieure a ~7 images")


# =========================================================================================
# non-nageuses
# =========================================================================================
def analyse_non_nageuses(T):
    """D et sigma par trajectoire: MSD(tau) = 2 d D tau + 2 d sigma^2, d = 2 en XY, 1 en Z."""
    lignes, pas_z, pas_xy = [], [], []
    for k, d in T[~T.nageuse].groupby("traj"):
        d = d.sort_values("t").set_index("t")
        if len(d) < 30:
            continue
        msd_xy, msd_z = [], []
        for tau in LAGS_MSD:
            e = d[["x", "y", "z"]].shift(-tau) - d[["x", "y", "z"]]
            e = e[(d.index.to_series().shift(-tau) == d.index + tau).to_numpy()].dropna()
            msd_xy.append(float((e.x ** 2 + e.y ** 2).mean()))
            msd_z.append(float((e.z ** 2).mean()))
        pxy = np.polyfit(LAGS_MSD, msd_xy, 1)
        pz = np.polyfit(LAGS_MSD, msd_z, 1)
        e1 = d[["x", "y", "z"]].diff().dropna()
        pas_xy.append(np.concatenate([e1.x, e1.y]))
        pas_z.append(e1.z.to_numpy())
        derive = (d[["x", "y", "z"]].iloc[-1] - d[["x", "y", "z"]].iloc[0]) / (d.index[-1] - d.index[0])
        lignes.append(dict(traj=k, images=len(d), z_median=float(d.z.median()),
                           D_xy=pxy[0] / 4, sigma_xy=float(np.sqrt(max(pxy[1], 0) / 4)),
                           D_z=pz[0] / 2, sigma_z=float(np.sqrt(max(pz[1], 0) / 2)),
                           derive_x=float(derive.x), derive_y=float(derive.y),
                           derive_z=float(derive.z)))
    pas_xy, pas_z = np.concatenate(pas_xy), np.concatenate(pas_z)

    def kurtosis(p):
        p = p - p.mean()
        return float(np.mean(p ** 4) / np.mean(p ** 2) ** 2)
    queue = dict(kurtosis_pas_xy=kurtosis(pas_xy), kurtosis_pas_z=kurtosis(pas_z),
                 part_pas_z_sup_1um=float(np.mean(np.abs(pas_z) > 1.0)),
                 note="kurtosis 3 = gaussien; au-dessus, des sauts")
    return pd.DataFrame(lignes), queue


# =========================================================================================
# programme principal
# =========================================================================================
def main():
    source = sys.argv[1] if len(sys.argv) > 1 else "replay"
    T = pd.read_csv(os.path.join(DOSSIER, "trajectoires_{}.csv".format(source)))
    sortie = os.path.join(DOSSIER, source)
    os.makedirs(sortie, exist_ok=True)

    # --- population ---
    par = T.groupby("traj").agg(nageuse=("nageuse", "first"), images=("t", "size"),
                                z=("z", "median"))
    par_image = T.groupby(["source", "t"]).size()
    volume_ml = CHAMP_UM ** 2 * (PAROIS_UM[1] - PAROIS_UM[0]) * 1e-12     # um^3 -> mL
    population = dict(
        trajectoires=int(len(par)), nageuses=int(par.nageuse.sum()),
        part_nageuses_trajectoires=float(par.nageuse.mean()),
        part_nageuses_points=float(T.nageuse.mean()),
        bacteries_par_image=quantiles(par_image),
        concentration_par_mL_mediane=float(par_image.median() / volume_ml),
        volume_observe_mL=volume_ml,
        z_nageuses=quantiles(T.z[T.nageuse], (0.05, 0.25, 0.5, 0.75, 0.95)),
        z_non_nageuses=quantiles(T.z[~T.nageuse], (0.05, 0.25, 0.5, 0.75, 0.95)),
        part_points_a_moins_de_10um_d_une_paroi=dict(
            nageuses=float(np.mean(distance_paroi(T.z[T.nageuse]) < 10)),
            non_nageuses=float(np.mean(distance_paroi(T.z[~T.nageuse]) < 10))))

    # --- nageuses ---
    traj_n, pas, virages = analyse_nageuses(T)
    dirige = pas[pas.dirige]
    correl, D_r, A_direction = persistance(pas)
    c_vitesse, tau_vitesse = fluctuation_vitesse(pas)
    # angle tourne d'une image a l'autre (pas consecutifs a direction definie)
    a1 = []
    for _, d in pas.groupby("traj"):
        U, ok, t = d[["ux", "uy", "uz"]].to_numpy(), d.dirige.to_numpy(), d.t.to_numpy()
        m = ok[:-1] & ok[1:] & (np.diff(t) == 1)
        a1.append(angle_deg(U[:-1][m], U[1:][m]))
    a1 = np.concatenate(a1)
    inclinaison = np.degrees(np.arcsin(np.clip(np.abs(dirige.vz) / dirige.v, 0, 1)))  # / plan XY
    dist = distance_paroi(dirige.z)
    tranches = [0, 5, 10, 20, 35, 60]
    incl_paroi = {}
    for a, b in zip(tranches[:-1], tranches[1:]):
        m = (dist >= a) & (dist < b)
        incl_paroi["{}-{} um".format(a, b)] = dict(
            elevation_mediane_deg=float(np.median(inclinaison[m])) if m.any() else None,
            points=int(m.sum()))
    images_dirigees = int(len(dirige))
    nageuses = dict(
        vitesse_par_trajectoire_um_par_image=quantiles(traj_n.v_mediane),
        vitesse_par_image=quantiles(pas.v),
        cv_vitesse_le_long_d_une_trajectoire=quantiles(traj_n.v_cv),
        temps_correlation_vitesse_images=tau_vitesse,
        D_r_rad2_par_image=D_r,
        D_r_note="pente de log <u.u> sur tau = 5..30; amplitude A = {:.3f} (bruit de la direction)".format(A_direction),
        temps_de_persistance_images=1 / (2 * D_r),
        correlation_direction=correl,
        angle_tourne_par_image_deg=quantiles(a1),
        virages=dict(critere="direction qui change de plus de {:g} deg en {} images".format(
                         ANGLE_VIRAGE, FENETRE_VIRAGE),
                     nombre=int(len(virages)),
                     frequence_par_image_de_nage=float(len(virages) / max(images_dirigees, 1)),
                     intervalle_moyen_images=float(images_dirigees / max(len(virages), 1)),
                     angle_deg=quantiles(virages.angle_deg) if len(virages) else {},
                     part_demi_tours_sup_150=float(np.mean(virages.angle_deg > 150)) if len(virages) else None,
                     v_min_pendant_sur_v_avant=quantiles(virages.v_min_pendant / virages.v_avant)
                     if len(virages) else {}),
        rectitude={"{} images".format(L): quantiles(traj_n["rectitude_{}".format(L)])
                   for L in (10, 25, 50) if "rectitude_{}".format(L) in traj_n},
        elevation_du_deplacement_deg=dict(toutes=quantiles(inclinaison),
                                          selon_distance_paroi=incl_paroi,
                                          note="0 = horizontal, 90 = selon Z"),
        ondulation=ondulation(T, pas))

    # --- non-nageuses ---
    traj_nn, queue = analyse_non_nageuses(T)
    non_nageuses = dict(D_xy_um2_par_image=quantiles(traj_nn.D_xy),
                        D_z_um2_par_image=quantiles(traj_nn.D_z),
                        sigma_xy_um=quantiles(traj_nn.sigma_xy),
                        sigma_z_um=quantiles(traj_nn.sigma_z),
                        derive_commune_um_par_image=dict(
                            x=float(traj_nn.derive_x.median()), y=float(traj_nn.derive_y.median()),
                            z=float(traj_nn.derive_z.median())),
                        queue_des_pas=queue)

    modele = dict(source=source, unites="um et images", population=population,
                  nageuses=nageuses, non_nageuses=non_nageuses)
    with open(os.path.join(sortie, "modele_statistique.json"), "w", encoding="utf-8") as f:
        json.dump(modele, f, indent=1, ensure_ascii=False)
    traj_n.to_csv(os.path.join(sortie, "par_trajectoire_nageuses.csv"), index=False)
    traj_nn.to_csv(os.path.join(sortie, "par_trajectoire_non_nageuses.csv"), index=False)
    virages.to_csv(os.path.join(sortie, "virages.csv"), index=False)
    figure(T, traj_n, a1, virages, correl, inclinaison, dist, traj_nn, sortie, source)
    resume(modele)


def resume(m):
    p, n, nn = m["population"], m["nageuses"], m["non_nageuses"]
    q = lambda d, k="p50": "{:.3g}".format(d.get(k, np.nan)) if d else "-"
    print("== {} ==".format(m["source"]))
    print("trajectoires {} dont {} nageuses ({:.0%}); points de nage {:.0%}".format(
        p["trajectoires"], p["nageuses"], p["part_nageuses_trajectoires"], p["part_nageuses_points"]))
    print("bacteries par image {} ; concentration {:.2g} /mL".format(
        q(p["bacteries_par_image"]), p["concentration_par_mL_mediane"]))
    print("Z nageuses p5/p50/p95 {} {} {} ; non-nageuses {} {} {}".format(
        q(p["z_nageuses"], "p5"), q(p["z_nageuses"]), q(p["z_nageuses"], "p95"),
        q(p["z_non_nageuses"], "p5"), q(p["z_non_nageuses"]), q(p["z_non_nageuses"], "p95")))
    print("vitesse par trajectoire p10/p50/p90 {} {} {} um/image ; CV le long {} ; correlation {} images".format(
        q(n["vitesse_par_trajectoire_um_par_image"], "p10"), q(n["vitesse_par_trajectoire_um_par_image"]),
        q(n["vitesse_par_trajectoire_um_par_image"], "p90"), q(n["cv_vitesse_le_long_d_une_trajectoire"]),
        n["temps_correlation_vitesse_images"]))
    print("D_r {:.4f} rad2/image (persistance {:.0f} images) ; angle par image p50/p90 {} {} deg".format(
        n["D_r_rad2_par_image"], n["temps_de_persistance_images"], q(n["angle_tourne_par_image_deg"]), q(n["angle_tourne_par_image_deg"], "p90")))
    v = n["virages"]
    print("virages: {} ; 1 tous les {:.0f} images de nage ; angle p25/p50/p75 {} {} {} ; demi-tours {} ; "
          "vitesse min/avant {}".format(v["nombre"], v["intervalle_moyen_images"], q(v["angle_deg"], "p25"),
                                       q(v["angle_deg"]), q(v["angle_deg"], "p75"),
                                       "{:.0%}".format(v["part_demi_tours_sup_150"]) if v["part_demi_tours_sup_150"] is not None else "-",
                                       q(v["v_min_pendant_sur_v_avant"])))
    print("rectitude 10/25/50 images: " + " ".join(q(r) for r in n["rectitude"].values()))
    print("elevation du deplacement par distance a la paroi: " + "; ".join(
        "{} {}".format(k, "{:.0f}".format(e["elevation_mediane_deg"]) if e["elevation_mediane_deg"] is not None else "-")
        for k, e in n["elevation_du_deplacement_deg"]["selon_distance_paroi"].items()))
    if n["ondulation"]:
        o = n["ondulation"]
        print("ondulation: perpendiculaire {:.3f} um, bruit {:.3f} um -> amplitude {:.3f} um".format(
            o["rms_perpendiculaire_nageuses_um"], o["rms_bruit_non_nageuses_um"], o["amplitude_rms_ondulation_um"]))
    print("non-nageuses: D_xy {} D_z {} um2/image ; sigma_xy {} sigma_z {} um ; kurtosis pas z {:.1f}".format(
        q(nn["D_xy_um2_par_image"]), q(nn["D_z_um2_par_image"]), q(nn["sigma_xy_um"]), q(nn["sigma_z_um"]),
        nn["queue_des_pas"]["kurtosis_pas_z"]))


def figure(T, traj_n, a1, virages, correl, inclinaison, dist, traj_nn, sortie, source):
    """Six panneaux, en anglais comme la publication, lisibles en noir et blanc."""
    fig, ax = plt.subplots(2, 3, figsize=(14, 8))
    noir = dict(color="#000000", histtype="step", linewidth=1.4)

    a = ax[0, 0]
    a.hist(traj_n.v_mediane, bins=np.linspace(0, 1.6, 33), **noir)
    a.set_xlabel("swimming speed per trajectory (µm/frame)")
    a.set_ylabel("trajectories")

    a = ax[0, 1]
    a.hist(a1, bins=np.linspace(0, 60, 31), density=True, label="frame to frame", **noir)
    if len(virages):
        a.hist(virages.angle_deg, bins=np.linspace(0, 180, 31), density=True, color="#1f5fbf",
               histtype="step", linestyle="--", linewidth=1.4, label="turns (> 90° in 5 frames)")
    a.set_xlabel("turning angle (°)")
    a.set_ylabel("density")
    a.legend(frameon=False, fontsize=8)

    a = ax[0, 2]
    tau = np.array(list(correl.keys()), dtype=float)
    a.plot(tau, list(correl.values()), color="#000000", marker="o", markersize=3)
    a.set_xlabel("lag τ (frames)")
    a.set_ylabel("direction correlation <u(t)·u(t+τ)>")
    a.set_ylim(0, 1.02)

    a = ax[1, 0]
    tranches = [0, 5, 10, 20, 35, 60]
    centres, med = [], []
    for lo, hi in zip(tranches[:-1], tranches[1:]):
        m = (dist >= lo) & (dist < hi)
        if m.any():
            centres.append(0.5 * (lo + hi))
            med.append(np.median(inclinaison[m]))
    a.plot(centres, med, color="#000000", marker="s")
    a.set_xlabel("distance to the nearest wall (µm)")
    a.set_ylabel("median elevation of motion (°, 0 = horizontal)")

    a = ax[1, 1]
    b = np.linspace(0, 110, 23)
    a.hist(T.z[T.nageuse], bins=b, density=True, label="swimmers", **noir)
    a.hist(T.z[~T.nageuse], bins=b, density=True, color="#e07b00", histtype="step",
           linestyle="--", linewidth=1.4, label="non-swimmers")
    a.set_xlabel("z (µm)")
    a.set_ylabel("density")
    a.legend(frameon=False, fontsize=8)

    a = ax[1, 2]
    a.scatter(traj_nn.D_xy, traj_nn.D_z, s=10, facecolors="none", edgecolors="#000000")
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("non-swimmers D_xy (µm²/frame)")
    a.set_ylabel("non-swimmers D_z (µm²/frame)")

    fig.suptitle("Bacterial dynamics, source: " + source, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(sortie, "statistiques.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
