"""
Filename: synthese.py

Choix du critere de focus et du type de seuil: synthese des mesures sur hologrammes simules.

Ce script ne mesure rien: il lit les resultats de deux bancs deja ecrits, lances une fois par
critere de focus (voir commandes.txt), et les met cote a cote.

  1. Banc de densite (report_benchmark/benchmark.py): 10 densites de N = 10 a 500 bacteries
     dans 1024 x 1024 pixels, 10 hologrammes par densite, balayage de K pour chaque type de
     seuil. Chaque critere de focus est juge a son propre meilleur K unique (celui qui
     maximise le F1 moyen sur les densites): comparer deux criteres au meme K n'aurait pas
     de sens, l'echelle du volume de focus change d'un critere a l'autre.

  2. Banc des paires (report_bacteria_pairs/etude_separation_paires.py): deux bacteries a
     distance d connue, 4 classes d'orientation, angle de paire de 0 a 90 deg. Seuil local
     MAD, chaque critere a son K unique du banc de densite. On y lit ce que la densite
     moyenne cache: la distance a partir de laquelle deux bacteries voisines sont separees,
     et les fausses detections (franges, fantomes) qu'un critere produit autour d'un objet.

Reglages communs, ceux de l'article: pixel 7 um, x40, 660 nm, n = 1,33, passe-haut 15 sans
passe-bas, sum_size 9, mailles 64 x 64 x 25, CCL 26-connexe, barycentre pondere.

Sorties, dans report_choix_focus_seuil/:
    densite_focus_seuil.csv        une ligne par (focus, seuil): K unique, F1, plage de K
    densite_par_N.csv              une ligne par (focus, seuil, N), au K unique
    paires_focus.csv               une ligne par focus: paires resolues, d50, temoins, artefacts
    paires_d50_par_classe.csv      d50 / d90 par (focus, classe), angles de paire confondus
    f1_vs_densite_focus.png        local MAD: F1, rappel, precision selon N, un trait par focus
    f1_vs_K_focus.png              local MAD: F1 selon K a trois densites, un trait par focus
    f1_vs_densite_seuils.png       un panneau par focus, un trait par type de seuil
    erreur_vs_densite_focus.png    local MAD: ecart-type X et Z selon N
    paires_taux_vs_d_focus.png     taux de paires resolues selon d, un panneau par classe

Usage:
    python report_choix_focus_seuil/synthese.py

Author: Simon BECKER
mail: simon.becker@univ-lorraine.fr

License: GNU General Public License v3.0
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
sys.path.insert(0, os.path.join(RACINE, "report_bacteria_pairs"))
sys.path.insert(0, os.path.join(RACINE, "utils"))

import etude_separation_paires as etude     # classement des paires, d50, style des graphes
import figures_artefacts as artefacts        # franges et fantomes de chaque hologramme
import style_figures as sf                  # traces et marqueurs lisibles en noir et blanc

FOCUS = ("SUM_OF_VARIANCE", "SUM_OF_GRADIENT", "SUM_OF_INTENSITY", "TENEGRAD",
         "SUM_OF_LAPLACIAN")
FOCUS_GUI = "SUM_OF_VARIANCE"
SEUILS = ("global sigma", "global MAD", "local sigma", "local MAD")
SEUIL_GUI = "local MAD"

REPETITIONS_PAIRES = 3          # les 3 premieres repetitions de chaque cas (voir commandes.txt)
TOLERANCE_F1 = 0.01             # plage de K: F1 moyen a moins de 0,01 du meilleur
DENSITES_K = (50, 200, 500)     # densites montrees dans f1_vs_K_focus.png


# --- ou sont les resultats -----------------------------------------------------------------
def dossier_densite(nom_focus):
    """SUM_OF_VARIANCE avec les 4 seuils, les autres criteres avec 3 (pas le local sigma).

    Tous sur les simulations actuelles (HOLOGRAM_DATA/SIMULATION/BACTERIA, upscale 4 en XY et
    en Z, 10 densites). report_benchmark/resultats_ss9_hp15_m64x25 date des simulations
    precedentes (8 densites, masque Z binaire): il ne se compare pas a ceux-ci.
    """
    if nom_focus == FOCUS_GUI:
        return os.path.join(ICI, "resultats_ss9_hp15_m64x25")
    return os.path.join(ICI, "resultats_ss9_hp15_m64x25_{}_global-sigma_global-MAD_local-MAD"
                        .format(nom_focus))


def k_unique(nom_focus, type_seuil=SEUIL_GUI):
    uni = pd.read_csv(os.path.join(dossier_densite(nom_focus), "K_unique.csv"))
    return float(uni[uni.seuil == type_seuil].K.iloc[0])


def dossier_paires(nom_focus):
    nom = "resultats_K{:g}".format(k_unique(nom_focus))
    if nom_focus != FOCUS_GUI:
        nom += "_" + nom_focus
    nom += "_rep{}".format(REPETITIONS_PAIRES)
    return os.path.join(RACINE, "report_bacteria_pairs", nom)


def focus_mesures_densite():
    return [f for f in FOCUS
            if os.path.exists(os.path.join(dossier_densite(f), "balayage_K.csv"))]


def focus_mesures_paires():
    return [f for f in focus_mesures_densite()
            if os.path.exists(os.path.join(dossier_paires(f), "mesures.csv"))]


# --- 1. banc de densite --------------------------------------------------------------------
def plage_de_K(f1_moyen):
    """Plus petit et plus grand K dont le F1 moyen est a moins de TOLERANCE_F1 du meilleur."""
    bons = f1_moyen[f1_moyen >= f1_moyen.max() - TOLERANCE_F1].index
    return float(min(bons)), float(max(bons))


def synthese_densite():
    lignes, par_n, courbes_k = [], [], []
    for nom_focus in focus_mesures_densite():
        d = dossier_densite(nom_focus)
        balayage = pd.read_csv(os.path.join(d, "balayage_K.csv"), dtype={"trouves": str})
        uni = pd.read_csv(os.path.join(d, "K_unique.csv"))
        opt = pd.read_csv(os.path.join(d, "K_optimal_par_densite.csv"))
        f1 = balayage.groupby(["seuil", "densite", "K"]).f1.mean().reset_index()
        for type_seuil in [s for s in SEUILS if s in set(uni.seuil)]:
            u = uni[uni.seuil == type_seuil].sort_values("densite")
            o = opt[opt.seuil == type_seuil]
            f = f1[f1.seuil == type_seuil]
            k_bas, k_haut = plage_de_K(f.groupby("K").f1.mean())
            lignes.append(dict(
                focus=nom_focus, seuil=type_seuil, K_unique=u.K.iloc[0],
                F1_moyen=u.f1.mean(), F1_moyen_K_par_densite=o.f1.mean(),
                F1_N10=u[u.densite == 10].f1.iloc[0], F1_N100=u[u.densite == 100].f1.iloc[0],
                F1_N500=u[u.densite == 500].f1.iloc[0],
                precision_N500=u[u.densite == 500].precision.iloc[0],
                rappel_N500=u[u.densite == 500].rappel.iloc[0],
                K_bas=k_bas, K_haut=k_haut, rapport_plage=k_haut / k_bas,
                sigma_x_N100_um=u[u.densite == 100].ecart_type_x.iloc[0] * 1e6,
                sigma_z_N100_um=u[u.densite == 100].ecart_type_z.iloc[0] * 1e6,
                biais_z_N100_um=u[u.densite == 100].biais_z.iloc[0] * 1e6))
            for _, l in u.iterrows():
                par_n.append(dict(focus=nom_focus, **l.to_dict()))
            for _, l in f.iterrows():
                courbes_k.append(dict(focus=nom_focus, **l.to_dict()))
    return pd.DataFrame(lignes), pd.DataFrame(par_n), pd.DataFrame(courbes_k)


def graphe_f1_vs_densite_focus(par_n, sortie):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for nom_focus, g in par_n[par_n.seuil == SEUIL_GUI].groupby("focus", sort=False):
        g = g.sort_values("densite")
        for ax, col in zip(axes, ("f1", "rappel", "precision")):
            ax.plot(g.densite, g[col], **sf.STYLE_FOCUS[nom_focus], ms=5,
                    label="{} (K = {:g})".format(sf.NOMS_FOCUS[nom_focus], g.K.iloc[0]))
    for ax, titre in zip(axes, ("F1", "recall", "precision")):
        ax.set_xlabel("bacteria per hologram")
        ax.set_title(titre)
    axes[0].legend(fontsize=8)
    fig.suptitle("Focus metrics, local MAD threshold, each at its best single K")
    fig.tight_layout()
    fig.savefig(os.path.join(sortie, "f1_vs_densite_focus.png"), dpi=150)
    plt.close(fig)


def graphe_f1_vs_K_focus(courbes_k, sortie):
    fig, axes = plt.subplots(1, len(DENSITES_K), figsize=(14, 4.2), sharey=True)
    c = courbes_k[courbes_k.seuil == SEUIL_GUI]
    for ax, densite in zip(axes, DENSITES_K):
        for nom_focus, g in c[c.densite == densite].groupby("focus", sort=False):
            g = g.sort_values("K")
            ax.semilogx(g.K, g.f1, **sf.STYLE_FOCUS[nom_focus], ms=4,
                        label=sf.NOMS_FOCUS[nom_focus])
        ax.set_title("N = {}".format(densite))
        ax.set_xlabel("K (local MAD threshold)")
        ax.set_ylim(0.5, 1.0)
    axes[0].set_ylabel("F1")
    axes[0].legend(fontsize=8)
    fig.suptitle("F1 versus K: the width of the plateau tells whether a single K fits all "
                 "densities")
    fig.tight_layout()
    fig.savefig(os.path.join(sortie, "f1_vs_K_focus.png"), dpi=150)
    plt.close(fig)


def graphe_f1_vs_densite_seuils(par_n, sortie):
    presents = [f for f in FOCUS if f in set(par_n.focus)]
    fig, axes = plt.subplots(1, len(presents), figsize=(3.4 * len(presents), 3.8),
                             sharey=True, squeeze=False)
    for ax, nom_focus in zip(axes[0], presents):
        p = par_n[par_n.focus == nom_focus]
        for type_seuil, g in p.groupby("seuil", sort=False):
            g = g.sort_values("densite")
            ax.plot(g.densite, g.f1, **sf.STYLE_SEUILS[type_seuil], ms=4,
                    label="{} (K = {:g})".format(sf.NOMS_SEUILS[type_seuil], g.K.iloc[0]))
        ax.set_title(sf.NOMS_FOCUS[nom_focus], fontsize=9)
        ax.set_xlabel("bacteria per hologram")
        ax.set_ylim(0.75, 1.0)
        ax.legend(fontsize=7)
    axes[0][0].set_ylabel("F1 at the single K")
    fig.suptitle("Threshold type, for each focus metric")
    fig.tight_layout()
    fig.savefig(os.path.join(sortie, "f1_vs_densite_seuils.png"), dpi=150)
    plt.close(fig)


def graphe_erreur_vs_densite_focus(par_n, sortie):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for nom_focus, g in par_n[par_n.seuil == SEUIL_GUI].groupby("focus", sort=False):
        g = g.sort_values("densite")
        for ax, col in zip(axes, ("ecart_type_x", "ecart_type_z")):
            ax.plot(g.densite, g[col] * 1e6, **sf.STYLE_FOCUS[nom_focus], ms=5,
                    label=sf.NOMS_FOCUS[nom_focus])
    for ax, axe in zip(axes, ("x", "z")):
        ax.set_xlabel("bacteria per hologram")
        ax.set_ylabel("standard deviation of the {} error (µm)".format(axe))
    axes[0].legend(fontsize=8)
    fig.suptitle("Position precision, local MAD threshold at the single K")
    fig.tight_layout()
    fig.savefig(os.path.join(sortie, "erreur_vs_densite_focus.png"), dpi=150)
    plt.close(fig)


# --- 2. banc des paires --------------------------------------------------------------------
def synthese_paires():
    lignes, d50, taux_tous = [], [], []
    for nom_focus in focus_mesures_paires():
        d = dossier_paires(nom_focus)
        mesures = pd.read_csv(os.path.join(d, "mesures.csv"))
        index = pd.read_csv(os.path.join(d, "index_traite.csv"))
        detections = pd.read_csv(os.path.join(d, "detections.csv"))
        art, _ = artefacts.table_artefacts(index, detections)

        paires, singles = mesures[~mesures.single], mesures[mesures.single]
        resolues = paires.categorie == "2 resolue"
        temoins = singles[singles.classe != "billes"]
        art_paires, art_singles = art[~art.single], art[art.single]
        lignes.append(dict(
            focus=nom_focus, K=k_unique(nom_focus), paires=len(paires),
            resolues=int(resolues.sum()), part_resolues=resolues.mean(),
            part_fusion=(paires.categorie == "1 (fusion)").mean(),
            part_mal_placees=(paires.categorie == "2 mal placees").mean(),
            part_plus_de_2=(paires.categorie == ">2").mean(),
            temoins=len(temoins), temoins_detectes=int(temoins.detecte.sum()),
            temoins_fragmentes=int((temoins.n_boite > 1).sum()),
            temoins_sigma_x_um=temoins.ex_um.std(), temoins_sigma_z_um=temoins.ez_um.std(),
            temoins_biais_z_um=temoins.ez_um.mean(),
            fwhm_xy_um=np.nanmedian(np.r_[temoins.fwhm_x_um, temoins.fwhm_y_um]),
            fwhm_z_um=temoins.fwhm_z_um.median(),
            franges_par_paire=art_paires.franges.mean(),
            fantomes_par_paire=art_paires.fantomes.mean(),
            franges_par_temoin=art_singles.franges.mean(),
            fantomes_par_temoin=art_singles.fantomes.mean()))

        # d50 / d90 par classe, angles de paire confondus: 3 repetitions par (angle, d) ne
        # suffisent pas pour un d50 par angle, mais 3 x 7 angles par d, si
        t = etude.taux_resolution(paires.assign(angle_deg=0.0))
        for _, l in etude.tableau_d50_d90(t).iterrows():
            d50.append(dict(focus=nom_focus, **l.drop("angle_deg").to_dict()))
        for _, l in t.iterrows():
            taux_tous.append(dict(focus=nom_focus, **l.drop("angle_deg").to_dict()))
    return pd.DataFrame(lignes), pd.DataFrame(d50), pd.DataFrame(taux_tous)


def graphe_paires_taux_vs_d(taux_tous, sortie):
    classes = [c for c in etude.CLASSES if c in set(taux_tous.classe)]
    fig, axes = plt.subplots(1, len(classes), figsize=(3.6 * len(classes), 3.8), sharey=True)
    for ax, classe in zip(np.atleast_1d(axes), classes):
        for nom_focus, g in taux_tous[taux_tous.classe == classe].groupby("focus", sort=False):
            g = g.sort_values("d_um")
            ax.plot(g.d_um, g.taux, **sf.STYLE_FOCUS[nom_focus], ms=4,
                    label=sf.NOMS_FOCUS[nom_focus])
        ax.set_title(sf.NOMS_CLASSES[classe], fontsize=9)
        ax.set_xlabel("center-to-center distance d (µm)")
        ax.set_ylim(-0.02, 1.02)
    np.atleast_1d(axes)[0].set_ylabel("fraction of pairs resolved")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.suptitle("Separation of two bacteria, local MAD threshold, each focus metric at its K "
                 "(all pair angles)")
    fig.tight_layout()
    fig.savefig(os.path.join(sortie, "paires_taux_vs_d_focus.png"), dpi=150)
    plt.close(fig)


# --- programme principal ------------------------------------------------------------------
def main():
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    etude.style_graphes()

    tableau, par_n, courbes_k = synthese_densite()
    tableau.to_csv(os.path.join(ICI, "densite_focus_seuil.csv"), index=False)
    par_n.to_csv(os.path.join(ICI, "densite_par_N.csv"), index=False)
    graphe_f1_vs_densite_focus(par_n, ICI)
    graphe_f1_vs_K_focus(courbes_k, ICI)
    graphe_f1_vs_densite_seuils(par_n, ICI)
    graphe_erreur_vs_densite_focus(par_n, ICI)

    print("1. Banc de densite (N = 10 a 500), chaque (focus, seuil) a son K unique")
    print(tableau.round(3).to_string(index=False))

    resume, d50, taux_tous = synthese_paires()
    if len(resume):
        resume.to_csv(os.path.join(ICI, "paires_focus.csv"), index=False)
        d50.to_csv(os.path.join(ICI, "paires_d50_par_classe.csv"), index=False)
        graphe_paires_taux_vs_d(taux_tous, ICI)
        print("\n2. Paires de bacteries, local MAD, chaque focus a son K unique")
        print(resume.round(3).to_string(index=False))
        print("\nd50 / d90 (um) par classe, angles de paire confondus")
        print(d50.pivot(index="classe", columns="focus", values="d50_um").round(2)
              .to_string())
        print(d50.pivot(index="classe", columns="focus", values="d90_um").round(2)
              .to_string())
    else:
        print("\n2. Paires: aucun resultat (etape 2 de commandes.txt pas encore faite)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
