# -*- coding: utf-8 -*-

"""
Filename: figures_artefacts.py

Description:
Les fausses detections propres aux paires: a quoi elles ressemblent, et jusqu'a quelle
distance on les observe.

Un objet seul ne donne qu'une detection (temoins SINGLE). Deux objets proches en donnent
parfois davantage: la reconstruction d'un hologramme en ligne additionne de facon coherente
les champs diffractes des deux objets, et leurs interferences depassent le seuil la ou il
n'y a rien. On distingue, par la taille de la composante:

    franges     petites composantes (moins de TAILLE_FANTOME voxels), souvent en anneau
                dans le plan median entre deux objets empiles selon Z
    fantomes    composantes de la taille d'une bacterie, decalees de quelques um

Une detection est un artefact si elle n'est attribuee a aucun des deux objets, ou qu'elle
soit dans le volume: l'hologramme ne contient que la paire, et beaucoup d'artefacts sont sur
l'axe de la paire a plus de 15 um en Z, hors de la boite de l'etude de separation. Attribution: chaque objet prend la detection la plus proche
a moins de 3 um en XY et 5 um en Z (attribution gloutonne, une detection par objet). Une
paire fusionnee (une seule detection pour deux objets) n'est pas un artefact: si un objet
reste sans detection, la plus grosse detection libre proche du segment qui relie les deux
objets est comptee comme la paire fusionnee.

Deux parties:

  1. sans GPU, a partir de resultats_K25/detections.csv (etude_separation_paires.py):
       artefacts.csv                      une ligne par hologramme: franges, fantomes
       artefacts_vs_d.png                 part des hologrammes avec au moins une frange /
                                          un fantome, selon d, une courbe par alpha
       artefacts_taille.png               taille des artefacts et d'une bacterie seule
       artefacts_distance_max.csv         plus grande distance ou l'on observe encore des
                                          franges / fantomes, par classe et alpha
  2. avec --vues (GPU): le volume de focus de quelques hologrammes, rapporte au seuil local
     (tout ce qui depasse 1 est detecte), en coupe XZ et XY:
       vues_franges.png     paire axiale (debout, alpha 90), d de 5 a 20 um
       vues_laterales.png   paire laterale (couchees cote a cote, alpha 0), d de 3 a 8 um
       vues_fantomes.png    le plus gros fantome de chaque classe

Usage:
    python report_bacteria_pairs/figures_artefacts.py
    python report_bacteria_pairs/figures_artefacts.py --vues

Author: Simon BECKER
mail: simon.becker@univ-lorraine.fr

License: GNU General Public License v3.0
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)

# les memes constantes et la meme lecture que l'etude de separation
import etude_separation_paires as etude

RESULTATS = os.path.join(ICI, "resultats_K25")
TAILLE_FANTOME = 200            # voxels; une bacterie seule en fait ~1 900, une bille ~8 300


# --- 1. artefacts de chaque hologramme (sans GPU) -----------------------------------------
def artefacts_hologramme(det, voxels, objets):
    """Indices des detections, dans tout le volume, qui ne sont attribuees a aucun objet."""
    dans = range(len(det))
    # couples (objet, detection) dans la tolerance, du plus proche au plus lointain
    couples = sorted((np.linalg.norm(det[j] - o), i, j) for i, o in enumerate(objets)
                     for j in dans if etude.proche(det[j], o))
    objets_pris, detections_prises = set(), set()
    for _, i, j in couples:
        if i not in objets_pris and j not in detections_prises:
            objets_pris.add(i)
            detections_prises.add(j)

    # Fusion: si un objet de la paire reste sans detection, la composante qui couvre les
    # deux objets a son barycentre entre eux, parfois a plus de 5 um de chacun (paire
    # axiale). La plus grosse detection libre proche du segment qui relie les deux objets
    # est alors la paire fusionnee, pas un artefact.
    if len(objets) == 2 and len(objets_pris) < 2:
        b1, b2 = objets
        libres = []
        for j in dans:
            if j in detections_prises:
                continue
            t = np.clip(np.dot(det[j] - b1, b2 - b1) / np.dot(b2 - b1, b2 - b1), 0, 1)
            if etude.proche(det[j], b1 + t * (b2 - b1)):    # point du segment le plus proche
                libres.append(j)
        if libres:
            detections_prises.add(max(libres, key=lambda j: voxels[j]))
    return [j for j in dans if j not in detections_prises]


def table_artefacts(index, detections):
    par_holo = {cle: g for cle, g in detections.groupby(["jeu", "case", "rep"])}
    lignes, tailles = [], []
    for ligne in index.itertuples(index=False):
        g = par_holo.get((ligne.jeu, ligne.case, ligne.rep))
        det = (g[["x_m", "y_m", "z_m"]].to_numpy(float) if g is not None
               else np.zeros((0, 3)))
        voxels = g["voxels"].to_numpy(int) if g is not None else np.zeros(0, int)
        objets = etude.positions_vraies(ligne)
        art = artefacts_hologramme(det, voxels, objets)
        petits = [j for j in art if voxels[j] < TAILLE_FANTOME]
        gros = [j for j in art if voxels[j] >= TAILLE_FANTOME]
        lignes.append(dict(jeu=ligne.jeu, case=ligne.case, classe=ligne.classe,
                           single=ligne.single, angle_deg=ligne.angle_deg, d_um=ligne.d_um,
                           rep=ligne.rep, franges=len(petits), fantomes=len(gros),
                           voxels_fantome_max=max([voxels[j] for j in gros], default=0)))
        milieu = np.mean(objets, axis=0)
        for j in art:
            e = det[j] - milieu
            tailles.append(dict(classe=ligne.classe, single=ligne.single,
                                angle_deg=ligne.angle_deg, d_um=ligne.d_um, case=ligne.case,
                                rep=ligne.rep, voxels=voxels[j], dx_um=e[0] * 1e6,
                                dy_um=e[1] * 1e6, dz_um=e[2] * 1e6))
    return pd.DataFrame(lignes), pd.DataFrame(tailles)


def distance_max(art):
    """Jusqu'ou l'on observe chaque artefact, par classe et angle de paire.

    d_max: plus grande distance ou au moins un hologramme sur 10 le montre encore;
    d_disparition: distance a partir de laquelle il touche au plus 1 hologramme sur 10 a
    toutes les distances suivantes (moins sensible a un cas isole). NaN si jamais observe,
    20 si encore present a la plus grande distance generee.
    """
    lignes = []
    for (classe, angle), g in art[~art.single].groupby(["classe", "angle_deg"]):
        ligne = dict(classe=classe, angle_deg=angle)
        for type_art in ("franges", "fantomes"):
            avec = g[g[type_art] > 0]
            ligne[type_art + "_d_max_um"] = avec.d_um.max() if len(avec) else np.nan
            part = (g[type_art] > 0).groupby(g.d_um).mean()
            trop = part.index[part > 0.1]
            if len(trop) == 0:
                ligne[type_art + "_d_disparition_um"] = np.nan
            elif trop.max() == part.index.max():
                ligne[type_art + "_d_disparition_um"] = part.index.max()
            else:
                ligne[type_art + "_d_disparition_um"] = part.index[part.index > trop.max()].min()
            ligne[type_art + "_hologrammes"] = len(avec)
        ligne["hologrammes"] = len(g)
        lignes.append(ligne)
    return pd.DataFrame(lignes)


def graphe_artefacts_vs_d(art, sortie):
    paires = art[~art.single]
    classes = [c for c in etude.CLASSES if c in set(paires.classe)]
    angles = sorted(paires.angle_deg.unique())
    couleurs = etude.couleurs_angles(angles)
    fig, axes = plt.subplots(2, len(classes), figsize=(4.2 * len(classes), 7.6),
                             sharex=True, sharey=True)
    for ligne_ax, type_art in enumerate(("franges", "fantomes")):
        for ax, classe in zip(axes[ligne_ax], classes):
            for angle in angles:
                g = paires[(paires.classe == classe) & (paires.angle_deg == angle)]
                part = (g[type_art] > 0).groupby(g.d_um).mean()
                if len(part):
                    ax.plot(part.index, part.values, color=couleurs[angle], marker="o",
                            markersize=3.5, linewidth=1.3, label="{:.0f} deg".format(angle))
            ax.set_xscale("log")
            ax.set_ylim(-0.03, 1.03)
            if ligne_ax == 0:
                ax.set_title(classe, fontsize=10)
            else:
                ax.set_xlabel("d centre a centre (um)")
        axes[ligne_ax, 0].set_ylabel("hologrammes avec au moins\n{} {}".format(
            "une frange (< {} voxels)".format(TAILLE_FANTOME) if type_art == "franges"
            else "un fantome (>= {} voxels)".format(TAILLE_FANTOME), ""))
    axes[0, 0].legend(title="angle alpha", fontsize=8, title_fontsize=8, frameon=False)
    # temoins: un objet seul ne doit en produire aucun
    temoins = art[art.single].groupby("classe")[["franges", "fantomes"]].sum()
    fig.suptitle("Fausses detections propres aux paires (temoins SINGLE: {} franges, {} "
                 "fantomes en tout)".format(int(temoins.franges.sum()),
                                            int(temoins.fantomes.sum())), fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(sortie, "artefacts_vs_d.png"), dpi=150)
    plt.close(fig)


def graphe_tailles(tailles, detections_single, sortie):
    fig, ax = plt.subplots(figsize=(8, 4.4))
    bins = np.geomspace(1, 1e5, 61)
    paires = tailles[~tailles.single]
    ax.hist(paires.voxels[paires.classe != "billes"], bins=bins, color="#d63384", alpha=0.7,
            label="artefacts, paires de bacteries")
    ax.hist(paires.voxels[paires.classe == "billes"], bins=bins, color="#555555", alpha=0.5,
            label="artefacts, paires de billes")
    for classe, coul in (("bacteries", "#00b894"), ("billes", "#257de0")):
        v = detections_single[classe]
        ax.axvspan(v.min(), v.max(), color=coul, alpha=0.2,
                   label="objet seul, {} ({:.0f} a {:.0f} voxels)".format(classe, v.min(),
                                                                           v.max()))
    ax.axvline(TAILLE_FANTOME, color="#9c9c9c", linestyle="--", linewidth=1)
    ax.text(TAILLE_FANTOME * 1.1, ax.get_ylim()[1] * 0.9, "frange | fantome", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("taille de la composante (voxels)")
    ax.set_ylabel("nombre d'artefacts")
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("Taille des fausses detections, comparee a celle d'un objet seul", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(sortie, "artefacts_taille.png"), dpi=150)
    plt.close(fig)


# --- 2. vues du volume de focus (GPU) -----------------------------------------------------
def volume_rapport_au_seuil(chemin_holo):
    """Volume de focus divise par le seuil local MAD (K = 25): > 1 = detecte."""
    import cupy as cp
    import focus
    import propagation as propag
    from focus import Focus_type
    from CCL3D import calc_threshold_local, mailles_fond_mad

    h = etude.lire_hologramme(chemin_holo)
    h_net = h / h.mean()
    bufs = [cp.zeros((etude.NB_PIX, etude.NB_PIX), dtype=t) for t in
            (cp.complex64,) * 3 + (cp.float32,) + (cp.complex64,) * 2]
    d_volume = cp.zeros((etude.NB_PLANE, etude.NB_PIX, etude.NB_PIX), dtype=cp.float32)
    propag.volume_propag_angular_spectrum_to_module(
        cp.asarray(h_net), *bufs, d_volume, etude.WAVELENGTH / etude.INDEX_MEDIUM,
        etude.MAGNIFICATION, etude.PIX_SIZE, etude.NB_PIX, etude.NB_PIX, etude.DISTANCE_INI,
        etude.DZ, etude.NB_PLANE, etude.PASSE_HAUT, etude.PASSE_BAS)
    focus.focus(d_volume, d_volume, etude.SUM_SIZE, Focus_type.SUM_OF_VARIANCE)
    infos = mailles_fond_mad(d_volume, etude.K_DEFAUT, etude.MAILLE_XY, etude.MAILLE_Z)
    d_seuil, _ = calc_threshold_local(d_volume, etude.K_DEFAUT, etude.MAILLE_XY,
                                      etude.MAILLE_Z, infos=infos)
    d_volume /= d_seuil
    del d_seuil, bufs
    return d_volume


def vues(exemples, index, detections, art_tailles, nom, titre, sortie, demi_z=25e-6):
    """Une colonne par exemple: coupe XZ (max sur +-1 um en Y) et coupe XY au plan choisi.

    exemples: liste de (case, rep, legende, plan de la coupe XY en um par rapport au milieu
    de la paire, 0 = plan median). demi_z: demi-hauteur de la coupe XZ (m).
    """
    import cupy as cp
    demi_xy = int(12e-6 / etude.DX)                 # +-12 um autour du milieu de la paire
    bande_y = int(1e-6 / etude.DX)
    fig, axes = plt.subplots(2, len(exemples), figsize=(3.6 * len(exemples), 8.2),
                             gridspec_kw=dict(height_ratios=(1.5, 1)), squeeze=False)
    norme = LogNorm(vmin=0.05, vmax=5)
    for k, (case, rep, legende, z_coupe) in enumerate(exemples):
        ligne = index[(index.case == case) & (index.rep == rep)].iloc[0]
        objets = np.array(etude.positions_vraies(ligne))
        milieu = objets.mean(axis=0)
        d_rapport = volume_rapport_au_seuil(os.path.join(etude.JEUX[ligne.jeu],
                                                         ligne.hologram_bmp))
        ix, iy = int(milieu[0] / etude.DX), int(milieu[1] / etude.DX)
        x0, x1 = ix - demi_xy, ix + demi_xy
        y0, y1 = iy - demi_xy, iy + demi_xy
        iz_min = max(int((milieu[2] - demi_z) / etude.DZ), 0)
        iz_max = min(int((milieu[2] + demi_z) / etude.DZ), etude.NB_PLANE)
        xz = cp.asnumpy(d_rapport[iz_min:iz_max, iy - bande_y:iy + bande_y + 1,
                                  x0:x1].max(axis=1))
        z_plan = milieu[2] + z_coupe * 1e-6
        iz = int(round(z_plan / etude.DZ))
        xy = cp.asnumpy(d_rapport[iz, y0:y1, x0:x1])
        del d_rapport
        cp.get_default_memory_pool().free_all_blocks()

        # axes en um par rapport au milieu de la paire
        etendue_x = (-demi_xy * etude.DX * 1e6, demi_xy * etude.DX * 1e6)
        etendue_z = ((iz_min * etude.DZ - milieu[2]) * 1e6, (iz_max * etude.DZ - milieu[2]) * 1e6)
        g = detections[(detections.case == case) & (detections.rep == rep)]
        a = art_tailles[(art_tailles.case == case) & (art_tailles.rep == rep)]

        ax = axes[0, k]
        im = ax.imshow(xz, origin="lower", aspect="auto", cmap="magma", norm=norme,
                       extent=(*etendue_x, *etendue_z))
        ax.contour(np.linspace(*etendue_x, xz.shape[1]), np.linspace(*etendue_z, xz.shape[0]),
                   xz, levels=[1], colors="#00e5ff", linewidths=0.8)
        ax.plot((objets[:, 0] - milieu[0]) * 1e6, (objets[:, 2] - milieu[2]) * 1e6, "x",
                color="white", markersize=8, markeredgewidth=1.8, label="true bacterium")
        ax.axhline((z_plan - milieu[2]) * 1e6, color="white", linestyle=":", linewidth=0.8)
        # frange: cercle, fantome: carre (formes distinctes, lisibles en noir et blanc)
        for _, r in a.iterrows():
            ax.plot(r.dx_um, r.dz_um, "o" if r.voxels < TAILLE_FANTOME else "s",
                    markerfacecolor="none", markersize=9, markeredgecolor="white",
                    markeredgewidth=1.5)
        ax.set_title(legende, fontsize=9)
        ax.set_xlabel("$x - x_c$ (µm)")
        ax.set_ylabel("$z - z_c$ (µm)" if k == 0 else "")
        ax.grid(False)

        ax = axes[1, k]
        ax.imshow(xy, origin="lower", cmap="magma", norm=norme,
                  extent=(*etendue_x, *etendue_x))
        ax.contour(np.linspace(*etendue_x, xy.shape[1]), np.linspace(*etendue_x, xy.shape[0]),
                   xy, levels=[1], colors="#00e5ff", linewidths=0.8)
        ax.set_title("plane $z - z_c$ = {:+.1f} µm".format((iz * etude.DZ - milieu[2]) * 1e6),
                     fontsize=9)
        ax.set_xlabel("$x - x_c$ (µm)")
        ax.set_ylabel("$y - y_c$ (µm)" if k == 0 else "")
        ax.grid(False)
        print("   {} rep {} : {} detections, {} artefacts".format(case, rep, len(g), len(a)),
              flush=True)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label="focus / local threshold")
    fig.suptitle(titre + "\ncrosses: true bacteria; contour: threshold (detected inside); "
                 "circles: fringe artifacts; squares: ghosts; dotted line: plane of the xy "
                 "section", fontsize=9)
    fig.savefig(os.path.join(sortie, nom), dpi=150, bbox_inches="tight")
    plt.close(fig)


# --- programme principal ------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("--vues", action="store_true",
                        help="ajoute les vues du volume de focus (GPU)")
    a = parser.parse_args()

    index = pd.read_csv(os.path.join(RESULTATS, "index_traite.csv"))
    detections = pd.read_csv(os.path.join(RESULTATS, "detections.csv"))
    art, tailles = table_artefacts(index, detections)
    art.to_csv(os.path.join(RESULTATS, "artefacts.csv"), index=False)
    tailles.to_csv(os.path.join(RESULTATS, "artefacts_detail.csv"), index=False)
    dmax = distance_max(art)
    dmax.to_csv(os.path.join(RESULTATS, "artefacts_distance_max.csv"), index=False)

    print("Temoins SINGLE: franges / fantomes")
    print(art[art.single].groupby("classe")[["franges", "fantomes"]].sum().to_string())
    print("\nPlus grande distance d (um) ou l'on observe encore l'artefact, et nombre "
          "d'hologrammes concernes (sur {} par classe et alpha)".format("~190"))
    print(dmax.to_string(index=False))

    # tailles d'un objet seul, pour situer les artefacts
    singles = index[index.single]
    cles = set(zip(singles.case, singles.rep))
    ds = detections[[c in cles for c in zip(detections.case, detections.rep)]]
    ds = ds.merge(singles[["case", "rep", "classe"]], on=["case", "rep"])
    ds = ds[ds.voxels >= TAILLE_FANTOME]
    taille_single = {"bacteries": ds.voxels[ds.classe != "billes"],
                     "billes": ds.voxels[ds.classe == "billes"]}

    etude.style_graphes()
    graphe_artefacts_vs_d(art, RESULTATS)
    graphe_tailles(tailles, taille_single, RESULTATS)

    if a.vues:
        # franges: deux bacteries debout empilees selon Z, de plus en plus ecartees
        franges = [("debout/SINGLE", 0, "standing, single bacterium", 0.0)] + [
            ("debout/angle_90/d_{:05.2f}um".format(d), 8,
             r"standing, $\alpha$ = 90°, d = {:g} µm".format(d), 0.0)
            for d in (5.0, 10.0, 15.0, 20.0)]
        vues(franges, index, detections, tailles, "vues_franges.png",
             "Fringes between two standing bacteria stacked along z", RESULTATS)
        # paire laterale: deux bacteries couchees cote a cote, de plus en plus ecartees
        laterales = [("couchees_perpendiculaires/angle_00/d_{:05.2f}um".format(d), 0,
                      "lying side by side, $\\alpha$ = 0°,\nd = {:g} µm".format(d), 0.0)
                     for d in (3.0, 5.0, 6.0, 7.0, 8.0)]
        vues(laterales, index, detections, tailles, "vues_laterales.png",
             "Two bacteria lying side by side (pair along x)", RESULTATS)
        # fantomes: les plus gros fantomes de bacteries, un par classe
        f = art[(art.fantomes > 0) & (art.classe != "billes")]
        f = f.sort_values("voxels_fantome_max", ascending=False).drop_duplicates("classe")
        exemples = []
        for _, r in f.iterrows():
            t = tailles[(tailles.case == r.case) & (tailles.rep == r.rep)
                        & (tailles.voxels >= TAILLE_FANTOME)]
            k = t.voxels.to_numpy().argmax()     # le plus gros fantome de l'hologramme
            exemples.append((r.case, r.rep, "{}\n$\\alpha$ = {:.0f}°, d = {:g} µm".format(
                etude.sf.NOMS_CLASSES[r.classe], r.angle_deg, r.d_um), t.dz_um.iloc[k]))
        vues(exemples, index, detections, tailles, "vues_fantomes.png",
             "Ghosts: bacterium-sized components with no bacterium", RESULTATS,
             demi_z=50e-6)
    print("\nresultats dans {}".format(RESULTATS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
