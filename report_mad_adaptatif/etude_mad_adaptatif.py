# -*- coding: utf-8 -*-

"""
Filename: etude_mad_adaptatif.py

Description:
Le decoupage adaptatif des composantes ("MAD adaptatif", methode de Michel Gross reecrite dans
report_mad_adaptatif/decoupage_adaptatif.py; sorti de code_locate/CCL3D.py le 2026-12-11) apporte-t-il quelque chose a HOLOTRACKER
Locate ? On le mesure sur les hologrammes simules, a verite terrain connue, en comparant sur
le MEME volume de focus:

    fixe        le pipeline de l'article: seuil local MAD de facteur K, CCL3D, barycentres
    adaptatif   le meme, puis decoupage_adaptatif sur ses composantes

Trois parties:

  paires    HOLOGRAM_DATA/SIMULATION/BACTERIA_PAIRS et SPHERE_PAIRS_D08, avec le protocole et le classement
            de report_bacteria_pairs/etude_separation_paires.py (repris tels quels):
              - a partir de quelle distance deux objets voisins sont-ils separes (d50, d90) ?
              - les temoins SINGLE (un objet seul) sont-ils coupes a tort ?
              - plus ou moins d'artefacts (report_bacteria_pairs/figures_artefacts.py) ?
            --jeux BACTERIA_PAIRS pour les bacteries seules; --repetitions 2 pour ne garder que
            2 hologrammes par cas (toutes les distances et tous les angles restent).
  densite   HOLOGRAM_DATA/SIMULATION/BACTERIA/N10 a N500, avec la lecture et l'appariement du benchmark
            de l'article (utils/benchmark_detection.py): rappel, precision, F1, biais et
            ecart-type en X, Y, Z, selon la densite. --par-densite 3: 3 hologrammes par N.
  films     HOLOGRAM_DATA/SIMULATION/REPLAY FILM REF: les films simules, a trajectoires vraies
            connues. Localisations fixes et adaptatives sur le meme volume, puis Link et les
            scores de report_suivi_films_simules/validation_suivi.py (IDF1, interruptions,
            fausses trajectoires, fantomes, dynamique). Ces films sont peu denses: ils jugent
            surtout si le decoupage coupe a tort des bacteries seules. Fond plat (le film n'a
            pas de fond fixe, voir validation_suivi.FOND_DEFAUT).

On note aussi le temps du pipeline fixe et celui du decoupage, par hologramme.

Reglages: ceux de l'article (passe-haut 15, SUM_OF_VARIANCE sum_size 9, mailles 64 x 64 x 25,
connexite 26). Le K de base est 25 par defaut; --K-base 15 20 25 teste l'idee "K bas pour
detecter, decoupage pour defaire les fusions".

Verification de fidelite (--verifie-michel): sur un hologramme de BACTERIA/N100, compare
decoupage_adaptatif au code d'origine de Michel (adaptive_ccl.adapt, profil 'balanced') sur le
meme volume, et verifie que l'ecart au fond recalcule redonne exactement les composantes du
seuil fixe. A lancer avant le reste: si les deux codes different, on jugerait autre chose que
sa methode.

Usage:
    python report_mad_adaptatif/etude_mad_adaptatif.py --verifie-michel
    python report_mad_adaptatif/etude_mad_adaptatif.py --parties paires --echantillon 40   (essai)
    python report_mad_adaptatif/etude_mad_adaptatif.py
    python report_mad_adaptatif/etude_mad_adaptatif.py --K-base 15 20 25
    python report_mad_adaptatif/etude_mad_adaptatif.py --sans-mesure   (analyse et graphes seuls)
    python report_mad_adaptatif/etude_mad_adaptatif.py --parties films paires densite
           --jeux BACTERIA_PAIRS --repetitions 2 --par-densite 3      (version courte)

Sorties, dans report_mad_adaptatif/resultats/:
    paires/detections.csv          une ligne par detection: methode, K_base, position (m),
                                   voxels, K du niveau retenu, composante parente
    paires/journal_decoupage.csv   une ligne par composante coupee
    paires/temps.csv               temps fixe et temps du decoupage, par hologramme
    paires/<methode>_K<K>/         le classement et les graphes de etude_separation_paires
    paires/comparaison_d50_d90.csv, comparaison_temoins.csv, comparaison_artefacts.csv
    paires/comparaison_d50_d90.png
    densite/lignes.csv             une ligne par (hologramme, methode, K_base)
    densite/comparaison.csv        une ligne par (methode, K_base, densite)
    densite/comparaison_densite.png
    films/<film>/localisations_<methode>_K<K>.csv   format de Locate, relisible par Link
    films/<film>/<methode>_K<K>/    sorties de validation_suivi (scores.json, tables)
    films/comparaison_films.csv     une ligne par (film, methode, K_base)
    verification_michel.txt

Author: Simon BECKER
mail: simon.becker@univ-lorraine.fr

License: GNU General Public License v3.0
"""

import argparse
import json
import os
import sys
import time

import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
sys.path.insert(0, os.path.join(RACINE, "code_locate"))
sys.path.insert(0, os.path.join(RACINE, "utils"))
sys.path.insert(0, os.path.join(RACINE, "report_bacteria_pairs"))

# Les reductions CuPy passent sinon par CUB, que nvcc doit compiler, et nvcc ne compile pas
# sur la machine de developpement (voir CLAUDE.md). A fixer avant l'import de cupy.
os.environ["CUPY_ACCELERATORS"] = ""

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import etude_separation_paires as etude     # protocole et classement des paires
import figures_artefacts as artefacts       # comptage des franges et fantomes
import benchmark_detection as banc          # lecture et appariement du benchmark

SORTIE = os.path.join(ICI, "resultats")
CHEMIN_MICHEL = os.path.join(RACINE, "holotracker_MICHEL", "holotracker_py-main")
SIMU_DENSITE = os.path.join(RACINE, "HOLOGRAM_DATA", "SIMULATION", "BACTERIA")

# --- optique et reglages: ceux de l'article, communs aux deux parties ---------------------
NB_PIX, DX, DZ, DISTANCE_INI = etude.NB_PIX, etude.DX, etude.DZ, etude.DISTANCE_INI
PASSE_HAUT, PASSE_BAS = etude.PASSE_HAUT, etude.PASSE_BAS
SUM_SIZE = etude.SUM_SIZE
MAILLE_XY, MAILLE_Z = etude.MAILLE_XY, etude.MAILLE_Z
CONNECTIVITE = etude.CONNECTIVITE
# profondeur du volume: les paires sont a Z = 50 um (200 plans suffisent), les objets du
# benchmark de densite vont jusqu'a 120 um (240 plans, comme report_benchmark/)
NB_PLANE_PAIRES = etude.NB_PLANE
NB_PLANE_DENSITE = banc.NB_PLANE

METHODES = ("fixe", "adaptatif")


# --- le calcul commun aux deux parties (GPU) ----------------------------------------------
def top():
    import cupy as cp
    cp.cuda.Stream.null.synchronize()
    return time.perf_counter()


class Pipeline:
    """Les tampons GPU et les deux etapes: volume de focus, puis detections fixes et adaptatives."""

    def __init__(self, nb_plane):
        import cupy as cp
        self.nb_plane = nb_plane
        self.bufs = [cp.zeros((NB_PIX, NB_PIX), dtype=t) for t in
                     (cp.complex64,) * 3 + (cp.float32,) + (cp.complex64,) * 2]
        self.d_volume = cp.zeros((nb_plane, NB_PIX, NB_PIX), dtype=cp.float32)
        self.d_binaire = cp.zeros((nb_plane, NB_PIX, NB_PIX), dtype=cp.bool_)

    def volume_focus(self, h_net):
        """Volume de module par spectre angulaire, puis volume de focus en place, comme le GUI."""
        import cupy as cp
        import focus
        import propagation as propag
        propag.volume_propag_angular_spectrum_to_module(
            cp.asarray(h_net), *self.bufs, self.d_volume, etude.WAVELENGTH / etude.INDEX_MEDIUM,
            etude.MAGNIFICATION, etude.PIX_SIZE, NB_PIX, NB_PIX, DISTANCE_INI, DZ,
            self.nb_plane, PASSE_HAUT, PASSE_BAS)
        focus.focus(self.d_volume, self.d_volume, SUM_SIZE, focus.Focus_type.SUM_OF_VARIANCE)

    def detections(self, K_base):
        """Detections fixes et adaptatives sur le volume de focus courant.

        Rend un dictionnaire: 'fixe' et 'adaptatif' (features au format CCA_CUDA_float),
        'niveaux' et 'parents' (de la sortie adaptative), 'journal', et les deux temps (s).
        """
        import cupy as cp
        from CCL3D import (CCA_CUDA_float, CCL3D, calc_threshold_local, mailles_fond_mad,
                           type_threshold)
        from decoupage_adaptatif import decoupage_adaptatif
        t0 = top()
        infos = mailles_fond_mad(self.d_volume, K_base, MAILLE_XY, MAILLE_Z)
        d_seuil, _ = calc_threshold_local(self.d_volume, K_base, MAILLE_XY, MAILLE_Z,
                                          infos=infos)
        d_labels, nb = CCL3D(self.d_binaire, self.d_volume, type_threshold.THRESHOLD, d_seuil,
                             CONNECTIVITE)
        del d_seuil
        vide = np.zeros((0, 5), dtype=np.float32)
        if nb == 0:
            del d_labels
            return dict(fixe=vide, adaptatif=vide, niveaux=np.zeros(0), parents=np.zeros(0, int),
                        journal=[], t_fixe=top() - t0, t_decoupage=0.0)
        fixe = CCA_CUDA_float(d_labels, self.d_volume, nb, 1, NB_PIX, NB_PIX, self.nb_plane,
                              DX, DX, DZ, z_offset=DISTANCE_INI)
        t1 = top()
        adaptatif, niveaux, parents, journal = decoupage_adaptatif(
            self.d_volume, d_labels, fixe, infos, K_base, DX, DX, DZ, z_offset=DISTANCE_INI)
        t2 = top()
        del d_labels
        cp.get_default_memory_pool().free_all_blocks()
        return dict(fixe=fixe, adaptatif=adaptatif, niveaux=niveaux, parents=parents,
                    journal=journal, t_fixe=t1 - t0, t_decoupage=t2 - t1)


def lignes_detections(r, K_base, **cle):
    """Les detections des deux methodes, une ligne chacune, avec la cle de l'hologramme."""
    lignes = []
    for n, p in enumerate(r["fixe"]):
        lignes.append(dict(cle, methode="fixe", K_base=K_base, x_m=float(p[1]), y_m=float(p[2]),
                           z_m=float(p[3]), voxels=int(p[4]), K_niveau=K_base, parent=n))
    for p, K, parent in zip(r["adaptatif"], r["niveaux"], r["parents"]):
        lignes.append(dict(cle, methode="adaptatif", K_base=K_base, x_m=float(p[1]),
                           y_m=float(p[2]), z_m=float(p[3]), voxels=int(p[4]),
                           K_niveau=float(K), parent=int(parent)))
    return lignes


def avancement(i, total, debut):
    if (i + 1) % 100 == 0 or i + 1 == total:
        ecoule = time.perf_counter() - debut
        print("   {} / {} hologrammes, {:.2f} s par hologramme, reste {:.0f} min".format(
            i + 1, total, ecoule / (i + 1), ecoule / (i + 1) * (total - i - 1) / 60), flush=True)


# --- partie 1: paires ---------------------------------------------------------------------
def mesure_paires(index, K_bases):
    for jeu, case in index[["jeu", "case"]].drop_duplicates().itertuples(index=False):
        etude.verifie_optique(jeu, case)
    pipeline = Pipeline(NB_PLANE_PAIRES)
    detections, journal, temps, largeurs = [], [], [], []
    debut = time.perf_counter()
    for i, ligne in enumerate(index.itertuples(index=False)):
        h = etude.lire_hologramme(os.path.join(etude.JEUX[ligne.jeu], ligne.hologram_bmp))
        pipeline.volume_focus(h / h.mean())
        cle = dict(jeu=ligne.jeu, case=ligne.case, rep=ligne.rep)
        for K_base in K_bases:
            r = pipeline.detections(K_base)
            detections += lignes_detections(r, K_base, **cle)
            journal += [dict(cle, K_base=K_base, **j) for j in r["journal"]]
            temps.append(dict(cle, K_base=K_base, composantes=len(r["fixe"]),
                              coupees=len(r["journal"]), t_fixe_s=r["t_fixe"],
                              t_decoupage_s=r["t_decoupage"]))
        # temoins seulement: largeurs de la reponse, pour le classement de etude
        if ligne.single:
            lx, ly, lz = etude.largeurs_reponse(pipeline.d_volume, etude.positions_vraies(ligne)[0])
            largeurs.append(dict(cle, fwhm_x_um=lx * 1e6, fwhm_y_um=ly * 1e6, fwhm_z_um=lz * 1e6))
        avancement(i, len(index), debut)
    return (pd.DataFrame(detections), pd.DataFrame(journal), pd.DataFrame(temps),
            pd.DataFrame(largeurs))


def analyse_paires(index, detections, largeurs, temps, sortie):
    """Classement de etude_separation_paires pour chaque (methode, K_base), puis comparaison."""
    etude.style_graphes()
    d5090_tous, temoins_tous, artefacts_tous, categories_tous = [], [], [], []
    for (methode, K_base), det in detections.groupby(["methode", "K_base"]):
        nom = "{} K = {:g}".format(methode, K_base)
        dossier = os.path.join(sortie, "{}_K{:g}".format(methode, K_base))
        os.makedirs(dossier, exist_ok=True)

        mesures = etude.classement(index, det, largeurs, 0)
        mesures.to_csv(os.path.join(dossier, "mesures.csv"), index=False)
        paires, singles = mesures[~mesures.single], mesures[mesures.single]
        taux = etude.taux_resolution(paires)
        taux.to_csv(os.path.join(dossier, "taux_resolution.csv"), index=False)
        d5090 = etude.tableau_d50_d90(taux)
        d5090.to_csv(os.path.join(dossier, "d50_d90.csv"), index=False)
        temoins = etude.tableau_temoins(singles)
        temoins.to_csv(os.path.join(dossier, "temoins_single.csv"), index=False)
        art, _ = artefacts.table_artefacts(index, det)
        art.to_csv(os.path.join(dossier, "artefacts.csv"), index=False)

        titre = "local MAD {}, SUM_OF_VARIANCE sum_size {}".format(nom, SUM_SIZE)
        etude.graphe_taux(taux, "d_um", "d centre a centre (um)", "taux_resolution_vs_d.png",
                          dossier, "Paires resolues - " + titre)
        etude.graphe_d50_d90(d5090, dossier, titre)
        etude.graphe_repartition(taux, dossier, "Detections dans la boite - " + titre)

        cle = dict(methode=methode, K_base=K_base)
        d5090_tous.append(d5090.assign(**cle))
        temoins_tous.append(temoins.assign(**cle))
        artefacts_tous.append(art.assign(**cle))
        categories_tous.append(paires.assign(**cle))

    d5090 = pd.concat(d5090_tous, ignore_index=True)
    temoins = pd.concat(temoins_tous, ignore_index=True)
    art = pd.concat(artefacts_tous, ignore_index=True)
    categories = pd.concat(categories_tous, ignore_index=True)

    # d50 / d90 cote a cote
    comparaison = d5090.pivot_table(index=["classe", "angle_deg"],
                                    columns=["methode", "K_base"],
                                    values=["d50_um", "d90_um"])
    comparaison.columns = ["{}_{}_K{:g}".format(v, m, k) for v, m, k in comparaison.columns]
    comparaison.reset_index().to_csv(os.path.join(sortie, "comparaison_d50_d90.csv"),
                                     index=False)
    # temoins: detectes, coupes a tort, erreur de position
    colonnes = ["methode", "K_base", "classe", "n", "detectes", "fragmentes",
                "fausses_hors_boite", "ez_moy_um", "ez_std_um", "voxels"]
    temoins[colonnes].to_csv(os.path.join(sortie, "comparaison_temoins.csv"), index=False)
    # artefacts par hologramme, et categories des paires
    resume_art = (art.groupby(["methode", "K_base", "classe", "single"])
                  [["franges", "fantomes"]].mean().reset_index())
    resume_art.to_csv(os.path.join(sortie, "comparaison_artefacts.csv"), index=False)
    repartition = (categories.groupby(["methode", "K_base", "classe"]).categorie
                   .value_counts(normalize=True).unstack(fill_value=0)
                   .reindex(columns=list(etude.CATEGORIES), fill_value=0).reset_index())
    repartition.to_csv(os.path.join(sortie, "comparaison_categories.csv"), index=False)
    resume_temps = temps.groupby("K_base")[["composantes", "coupees", "t_fixe_s",
                                           "t_decoupage_s"]].mean().reset_index()
    resume_temps.to_csv(os.path.join(sortie, "comparaison_temps.csv"), index=False)

    graphe_comparaison_d50(d5090, sortie)

    print("\n=== Paires ===")
    print("\nTemoins SINGLE (un objet seul): detectes et coupes a tort")
    print(temoins[colonnes].round(2).to_string(index=False))
    print("\nd50 et d90 (um, centre a centre)")
    print(comparaison.round(2).to_string())
    print("\nArtefacts par hologramme (franges < 200 voxels, fantomes >= 200; les voxels d'un "
          "coeur ne sont pas ceux d'une composante entiere)")
    print(resume_art.round(3).to_string(index=False))
    print("\nCategories des paires (part)")
    print(repartition.round(3).to_string(index=False))
    print("\nTemps moyen par hologramme (s)")
    print(resume_temps.round(3).to_string(index=False))


def graphe_comparaison_d50(d5090, sortie):
    """d50 et d90 selon l'angle de la paire: une colonne par classe, une courbe par methode."""
    classes = [c for c in etude.CLASSES if c in set(d5090.classe)]
    versions = list(d5090.groupby(["methode", "K_base"]).groups)
    couleurs = dict(zip(versions, plt.cm.tab10(np.arange(len(versions)))))
    fig, axes = plt.subplots(2, len(classes), figsize=(3.6 * len(classes), 7), sharex=True,
                             sharey="row")
    axes = np.atleast_2d(axes)
    for i, niveau in enumerate(("d50", "d90")):
        for j, classe in enumerate(classes):
            ax = axes[i, j]
            for (methode, K_base) in versions:
                g = d5090[(d5090.classe == classe) & (d5090.methode == methode)
                          & (d5090.K_base == K_base)].sort_values("angle_deg")
                c = couleurs[(methode, K_base)]
                ax.plot(g.angle_deg, g[niveau + "_um"], color=c, marker="o", markersize=4,
                        linestyle="--" if methode == "fixe" else "-", linewidth=1.4,
                        label="{} K = {:g}".format(methode, K_base))
                # triangle: niveau jamais atteint (valeur minoree)
                jamais = g[niveau + "_borne"] == ">"
                ax.plot(g.angle_deg[jamais], g[niveau + "_um"][jamais], linestyle="none",
                        marker="^", markersize=8, markerfacecolor="white", markeredgecolor=c)
            ax.set_title("{} - {}".format(classe, niveau), fontsize=9)
            ax.set_xticks(range(0, 91, 30))
            ax.set_ylim(bottom=0)
        axes[i, 0].set_ylabel("{} centre a centre (um)".format(niveau))
    for ax in axes[1]:
        ax.set_xlabel("angle alpha (0 laterale, 90 axiale)")
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle("Distance de separation: seuil fixe (tirets) et decoupage adaptatif (trait "
                 "plein)\ntriangle: niveau jamais atteint jusqu'a 20 um", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(sortie, "comparaison_d50_d90.png"), dpi=150)
    plt.close(fig)


# --- partie 2: densite --------------------------------------------------------------------
def mesure_densite(K_bases, densites, par_densite=0):
    pipeline = Pipeline(NB_PLANE_DENSITE)
    hologrammes = [(dossier, n) for dossier in banc.dossiers_simulation(SIMU_DENSITE)
                   for n in (banc.numeros_hologrammes(dossier)[:par_densite] if par_densite
                             else banc.numeros_hologrammes(dossier))]
    lignes, debut, i = [], time.perf_counter(), 0
    for dossier, n in hologrammes:
        h_net, vrai, phi = banc.lire_simulation(dossier, n)
        if densites and len(vrai) not in densites:
            continue
        pipeline.volume_focus(h_net)
        for K_base in K_bases:
            r = pipeline.detections(K_base)
            for methode in METHODES:
                det = r[methode][:, 1:4]
                trouve, n_app, ecarts = banc.apparie(det, vrai)
                rappel = trouve.mean()
                precision = n_app / len(det) if len(det) else np.nan
                ligne = dict(densite=len(vrai), hologramme=n, methode=methode, K_base=K_base,
                             detections=len(det), appariees=n_app, rappel=rappel,
                             precision=precision,
                             f1=2 * rappel * precision / (rappel + precision)
                             if len(det) and rappel + precision else 0.0,
                             coupees=len(r["journal"]), t_fixe_s=r["t_fixe"],
                             t_decoupage_s=r["t_decoupage"] if methode == "adaptatif" else 0.0)
                # sommes pour regrouper biais et ecart-type sur une densite
                for axe, col in enumerate("xyz"):
                    e = ecarts[:, axe] if n_app else np.zeros(0)
                    ligne["somme_e" + col] = float(e.sum())
                    ligne["somme_e2" + col] = float((e ** 2).sum())
                lignes.append(ligne)
        avancement(i, len(hologrammes), debut)
        i += 1
    return pd.DataFrame(lignes)


def analyse_densite(lignes, sortie):
    resume = []
    for (methode, K_base, densite), g in lignes.groupby(["methode", "K_base", "densite"]):
        n_app = g.appariees.sum()
        ligne = dict(methode=methode, K_base=K_base, densite=densite, rappel=g.rappel.mean(),
                     precision=g.precision.mean(), f1=g.f1.mean(),
                     detections_par_holo=g.detections.mean(),
                     coupees_par_holo=g.coupees.mean(),
                     t_par_holo_s=(g.t_fixe_s + g.t_decoupage_s).mean())
        for col in "xyz":
            biais = g["somme_e" + col].sum() / n_app if n_app else np.nan
            ligne["biais_" + col + "_um"] = biais * 1e6
            ligne["ecart_type_" + col + "_um"] = (
                np.sqrt(g["somme_e2" + col].sum() / n_app - biais ** 2) * 1e6 if n_app
                else np.nan)
        resume.append(ligne)
    resume = pd.DataFrame(resume)
    resume.to_csv(os.path.join(sortie, "comparaison.csv"), index=False)

    etude.style_graphes()
    versions = list(resume.groupby(["methode", "K_base"]).groups)
    couleurs = dict(zip(versions, plt.cm.tab10(np.arange(len(versions)))))
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    for (methode, K_base) in versions:
        g = resume[(resume.methode == methode) & (resume.K_base == K_base)].sort_values("densite")
        style = dict(color=couleurs[(methode, K_base)], marker="o", markersize=4,
                     linestyle="--" if methode == "fixe" else "-",
                     label="{} K = {:g}".format(methode, K_base))
        axes[0].plot(g.densite, g.f1, **style)
        axes[1].plot(g.densite, g.rappel, **style)
        axes[2].plot(g.densite, g.ecart_type_z_um, **style)
        axes[3].plot(g.densite, g.t_par_holo_s, **style)
    for ax, titre in zip(axes, ("F1", "rappel", "ecart-type en Z (um)",
                                "temps seuil + CCL (+ decoupage) par hologramme (s)")):
        ax.set_xscale("log")
        ax.set_xlabel("bacteries par hologramme")
        ax.set_title(titre, fontsize=10)
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("BACTERIA/N10 a N500: seuil fixe (tirets) et decoupage adaptatif (trait plein)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(sortie, "comparaison_densite.png"), dpi=150)
    plt.close(fig)

    print("\n=== Densite ===")
    print(resume[["methode", "K_base", "densite", "rappel", "precision", "f1",
                  "coupees_par_holo", "biais_z_um", "ecart_type_z_um", "t_par_holo_s"]]
          .round(3).to_string(index=False))


# --- verification de fidelite au code de Michel -------------------------------------------
# --- partie 3: films simules (trajectoires vraies) ----------------------------------------
def suivi():
    """report_suivi_films_simules/validation_suivi.py, importe a la demande (trackpy)."""
    sys.path.insert(0, os.path.join(RACINE, "report_suivi_films_simules"))
    import validation_suivi
    return validation_suivi


def mesure_films(K_bases, sortie):
    """Localise chaque film avec les deux methodes; ecrit un CSV au format de Locate par
    (film, methode, K). Rend la liste des (film, methode, K, chemin du CSV)."""
    from PIL import Image
    vs = suivi()
    films = sorted(f for f in os.listdir(vs.FILMS)
                   if os.path.exists(os.path.join(vs.FILMS, f, "verite_terrain.csv")))
    pipeline = Pipeline(NB_PLANE_DENSITE)      # Z jusqu'a ~110 um: 240 plans, comme Locate
    sorties = []
    for film in films:
        dossier = os.path.join(vs.FILMS, film)
        images = sorted(f for f in os.listdir(dossier) if f.lower().endswith(".bmp"))
        hologrammes = [np.asarray(Image.open(os.path.join(dossier, f)), dtype=np.float32)
                       for f in images]
        fond = np.mean([h.mean() for h in hologrammes])          # fond plat
        print("films: {}, {} hologrammes".format(film, len(hologrammes)), flush=True)
        lignes = {(m, K): [] for m in METHODES for K in K_bases}
        debut = time.perf_counter()
        for i, h in enumerate(hologrammes):
            pipeline.volume_focus(h / fond)
            for K_base in K_bases:
                r = pipeline.detections(K_base)
                for methode in METHODES:
                    for n, p in enumerate(r[methode]):
                        lignes[methode, K_base].append({
                            "HOLOGRAM NUMBER": i + 1, "OBJECT NUMBER": n + 1,
                            "X POSITION (m)": float(p[1]), "Y POSITION (m)": float(p[2]),
                            "Z POSITION (m)": float(p[3]), "NUMBER OF VOXEL": int(p[4])})
            avancement(i, len(hologrammes), debut)
        os.makedirs(os.path.join(sortie, film), exist_ok=True)
        for (methode, K_base), l in lignes.items():
            chemin = os.path.join(sortie, film, "localisations_{}_K{:g}.csv".format(methode, K_base))
            pd.DataFrame(l).to_csv(chemin, index=False)
            sorties.append((film, methode, K_base, chemin))
    return sorties


def analyse_films(sorties, sortie):
    """Link et scores de validation_suivi pour chaque CSV; tableau de comparaison."""
    vs = suivi()
    lignes = []
    for film, methode, K_base, chemin in sorties:
        r = vs.evaluer(film, chemin, os.path.join(sortie, film, "{}_K{:g}".format(methode, K_base)))
        lignes.append(dict(methode=methode, K_base=K_base, **vs.ligne_resume(r)))
        print(json.dumps(lignes[-1], ensure_ascii=False), flush=True)
    tableau = pd.DataFrame(lignes)
    tableau.to_csv(os.path.join(sortie, "comparaison_films.csv"), index=False, float_format="%.4f")
    return tableau


def verifie_michel(chemin_michel, fichier):
    """Sur un hologramme de BACTERIA/N100: (1) l'ecart au fond recalcule redonne-t-il les
    composantes du seuil fixe ? (2) decoupage_adaptatif donne-t-il les memes detections que
    adaptive_ccl.adapt de Michel, sur le meme volume ?"""
    import cupy as cp
    from scipy.optimize import linear_sum_assignment
    from CCL3D import CCL3D, calc_threshold_local, mailles_fond_mad, type_threshold
    from decoupage_adaptatif import boites_englobantes, ecart_au_fond
    if not os.path.isdir(chemin_michel):
        raise FileNotFoundError("code de Michel introuvable: {}".format(chemin_michel))
    # adaptive_ccl importe CCL3D: c'est celui de code_locate, deja sur le chemin, dont les
    # fonctions utilisees sont identiques a la copie historical/ de Michel
    sys.path.insert(1, chemin_michel)
    from adaptive_ccl import adapt

    lignes_sortie = []
    def note(texte=""):
        print(texte, flush=True)
        lignes_sortie.append(texte)

    # dossier N100 lui-meme, ou son sous-dossier horodate (voir banc.dossiers_simulation)
    dossier = next(d for d in banc.dossiers_simulation(SIMU_DENSITE)
                   if "N100" in (os.path.basename(os.path.normpath(d)),
                                 os.path.basename(os.path.dirname(os.path.normpath(d)))))
    n = banc.numeros_hologrammes(dossier)[0]
    h_net, vrai, _ = banc.lire_simulation(dossier, n)
    note("hologramme {} de {} ({} bacteries)".format(n, dossier, len(vrai)))
    pipeline = Pipeline(NB_PLANE_DENSITE)
    pipeline.volume_focus(h_net)
    K_base = 25.0

    # (1) coherence entre ecart_au_fond et le seuil de calc_threshold_local
    infos = mailles_fond_mad(pipeline.d_volume, K_base, MAILLE_XY, MAILLE_Z)
    d_seuil, _ = calc_threshold_local(pipeline.d_volume, K_base, MAILLE_XY, MAILLE_Z,
                                      infos=infos)
    d_labels, nb = CCL3D(pipeline.d_binaire, pipeline.d_volume, type_threshold.THRESHOLD,
                         d_seuil, CONNECTIVITE)
    del d_seuil
    boites = boites_englobantes(d_labels, nb)
    fond, sigma = cp.asnumpy(infos["fond"]), cp.asnumpy(infos["sigma"])
    differents, total = 0, 0
    for z0, y0, x0, z1, y1, x1 in boites[:50]:
        boite = (slice(z0, z1 + 1), slice(y0, y1 + 1), slice(x0, x1 + 1))
        r = ecart_au_fond(cp.asnumpy(pipeline.d_volume[boite]), (z0, y0, x0), fond, sigma,
                          infos["mailles"])
        differents += int(((r > K_base) != (cp.asnumpy(d_labels[boite]) > 0)).sum())
        total += r.size
    note("(1) r > K contre composantes du seuil fixe, 50 premieres boites: {} voxels "
         "differents sur {}".format(differents, total))
    del d_labels
    cp.get_default_memory_pool().free_all_blocks()

    # (2) les deux codes sur le meme volume
    r = pipeline.detections(K_base)
    a = r["adaptatif"][:, 1:4] * 1e6                       # um, comme Michel
    sortie_michel, evenements = adapt(pipeline.d_volume, int(K_base), "balanced",
                                      DX * 1e6, DZ * 1e6)
    b = np.array([q[:3] for q in sortie_michel["balanced"]]).reshape(-1, 3)
    note("(2) composantes au seuil fixe: {} ; coupees: {} ici, {} chez Michel".format(
        len(r["fixe"]), len(r["journal"]), len(evenements)))
    note("    detections apres decoupage: {} ici, {} chez Michel".format(len(a), len(b)))
    if len(a) and len(b):
        d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
        i, j = linear_sum_assignment(d)
        note("    appariement: {} couples, ecart median {:.2e} um, max {:.2e} um, "
             "{} couples a plus de 0,01 um".format(len(i), np.median(d[i, j]), d[i, j].max(),
                                                   int((d[i, j] > 0.01).sum())))
    niveaux_ici = sorted((j["parent"], j["K"], j["nb_coeurs"]) for j in r["journal"])
    niveaux_michel = sorted((e["parent"], e["level"], e["nchildren"]) for e in evenements)
    note("    composantes coupees (parent, K, coeurs) identiques: {}".format(
        niveaux_ici == niveaux_michel))
    if niveaux_ici != niveaux_michel:
        note("      ici:    {}".format(niveaux_ici))
        note("      Michel: {}".format(niveaux_michel))
    with open(fichier, "w", encoding="utf-8") as f:
        f.write("\n".join(lignes_sortie) + "\n")


# --- programme principal ------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("--parties", nargs="+", default=["paires", "densite"],
                        choices=["paires", "densite", "films"])
    parser.add_argument("--jeux", nargs="+", default=list(etude.JEUX), choices=list(etude.JEUX),
                        help="paires: jeux a traiter (defaut: tous)")
    parser.add_argument("--repetitions", type=int, default=0,
                        help="paires: ne garder que les N premieres repetitions de chaque cas")
    parser.add_argument("--par-densite", type=int, default=0,
                        help="densite: ne traiter que les N premiers hologrammes de chaque N")
    parser.add_argument("--K-base", type=float, nargs="+", default=[25.0],
                        help="facteur(s) du seuil local MAD de base (defaut 25, celui de l'article)")
    parser.add_argument("--echantillon", type=int, default=0,
                        help="paires: ne traiter que N hologrammes tires au hasard par jeu, plus "
                             "les temoins")
    parser.add_argument("--densites", type=int, nargs="+", default=None,
                        help="densite: ne traiter que ces N (defaut: toutes)")
    parser.add_argument("--sans-mesure", action="store_true",
                        help="refait analyse et graphes depuis les CSV, sans GPU")
    parser.add_argument("--verifie-michel", action="store_true",
                        help="compare au code d'origine de Michel sur un hologramme, puis s'arrete")
    parser.add_argument("--chemin-michel", default=CHEMIN_MICHEL)
    a = parser.parse_args()
    os.makedirs(SORTIE, exist_ok=True)

    if a.verifie_michel:
        verifie_michel(a.chemin_michel, os.path.join(SORTIE, "verification_michel.txt"))
        return 0

    if "paires" in a.parties:
        # une version reduite ecrit ailleurs que l'etude complete
        suffixe = ("_essai{}".format(a.echantillon) if a.echantillon else "") + \
                  ("_rep{}".format(a.repetitions) if a.repetitions else "") + \
                  ("_" + "_".join(a.jeux) if sorted(a.jeux) != sorted(etude.JEUX) else "")
        sortie = os.path.join(SORTIE, "paires" + suffixe)
        os.makedirs(sortie, exist_ok=True)
        fichiers = {nom: os.path.join(sortie, nom + ".csv") for nom in
                    ("index_traite", "detections", "journal_decoupage", "temps", "largeurs_single")}
        if a.sans_mesure:
            index, detections, journal, temps, largeurs = (pd.read_csv(fichiers[nom]) for nom in
                                                           fichiers)
        else:
            index = pd.concat([etude.lire_index(j) for j in a.jeux], ignore_index=True)
            if a.repetitions:
                # les N premieres repetitions de chaque cas; les temoins SINGLE restent tous
                rang = index.groupby("case").rep.rank(method="first")
                index = index[index.single | (rang <= a.repetitions)].reset_index(drop=True)
            if a.echantillon:
                tires = index[~index.single].groupby("jeu", group_keys=False).apply(
                    lambda g: g.sample(min(a.echantillon, len(g)), random_state=0))
                index = pd.concat([index[index.single], tires], ignore_index=True)
            print("paires: {} hologrammes, K de base {}".format(len(index), a.K_base), flush=True)
            detections, journal, temps, largeurs = mesure_paires(index, a.K_base)
            for nom, df in zip(fichiers, (index, detections, journal, temps, largeurs)):
                df.to_csv(fichiers[nom], index=False)
        analyse_paires(index, detections, largeurs, temps, sortie)

    if "densite" in a.parties:
        sortie = os.path.join(SORTIE, "densite" + ("_{}par_N".format(a.par_densite) if a.par_densite else ""))
        os.makedirs(sortie, exist_ok=True)
        fichier = os.path.join(sortie, "lignes.csv")
        if a.sans_mesure:
            lignes = pd.read_csv(fichier)
        else:
            print("densite: K de base {}".format(a.K_base), flush=True)
            lignes = mesure_densite(a.K_base, a.densites, a.par_densite)
            lignes.to_csv(fichier, index=False)
        analyse_densite(lignes, sortie)

    if "films" in a.parties:
        sortie = os.path.join(SORTIE, "films")
        os.makedirs(sortie, exist_ok=True)
        if a.sans_mesure:
            sorties = [(f, m, K, os.path.join(sortie, f, "localisations_{}_K{:g}.csv".format(m, K)))
                       for f in sorted(os.listdir(sortie)) if os.path.isdir(os.path.join(sortie, f))
                       for m in METHODES for K in a.K_base]
        else:
            sorties = mesure_films(a.K_base, sortie)
        analyse_films(sorties, sortie)

    print("\nresultats dans {}".format(SORTIE))
    return 0


if __name__ == "__main__":
    sys.exit(main())
