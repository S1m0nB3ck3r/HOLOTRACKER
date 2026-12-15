# -*- coding: utf-8 -*-

"""
Filename: validation_suivi.py

Description:
Validation de la chaine complete HoloTracker Locate -> Link sur les films simules de
HOLOGRAM_DATA/SIMULATION/REPLAY FILM REF/, dont on connait la verite terrain (verite_terrain.csv: position et
numero de trajectoire de chaque bacterie a chaque image).

La question posee: une fois les detections liees en trajectoires, combien de trajectoires
sont justes, combien sont coupees, combien echangent leur identite, combien sont fausses
(et parmi elles, combien de fantomes a ~5,5 um en Z), et la dynamique mesuree (vitesses,
diffusion, part de nageuses) est-elle celle qui a ete simulee ?

Etapes, pour chaque film:
  1. Locate (carte graphique, option --localiser): le script hors interface
     code_locate/script_localisation_pipeline_local_MAD_CCL.py (la combinaison du GUI),
     execute tel quel, trois lignes remplacees: dossier du film, CSV de sortie, et fichier
     de l'hologramme moyen (ecrit dans resultats/<film>/, pour ne pas toucher au dossier du
     film). Meme principe que report_bacteria_dynamics/localiser_film.py.
     Le fond: voir FOND ci-dessous.
  2. Link: report_bacteria_dynamics/dynamique_bacteries.lier (memes reglages que pour le
     film reel: rayon 5 um, memoire 3, au moins 20 points), puis la regle des fantomes de
     dynamique_bacteries.fantomes (deux trajectoires a decalage constant de 4 a 7,5 um en Z:
     on retire celle qui a le moins de voxels). On evalue les deux: "link" et
     "link_sans_fantomes".
  3. Appariement image par image (methode hongroise) entre points vrais et points suivis,
     sous les tolerances du banc de detection (report_benchmark): 3 um en XY, 5 um en Z,
     cout dXY + dZ.
  4. Scores (definitions plus bas, fonction scores_suivi).
  5. Dynamique: dynamique_bacteries.analyser sur la verite (vrais numeros de trajectoire,
     sans Link) et sur les trajectoires suivies: memes estimateurs des deux cotes.

Scores. Les trajectoires vraies "attendues" sont celles d'au moins LONGUEUR_MIN images:
Link ne garde rien de plus court, il serait injuste de les compter perdues.
  - detection (avant Link): rappel et precision par point, comme en section 6 de l'article.
  - MOTA = 1 - (manques + fausses alarmes + changements d'identite) / points vrais.
  - IDF1 (Ristani et al. 2016): chaque trajectoire vraie est associee a au plus une
    trajectoire suivie, et reciproquement, de facon a maximiser le nombre d'images ou les
    deux sont a moins de la tolerance l'une de l'autre (IDTP). IDF1 = 2 IDTP / (points vrais
    + points suivis). Vaut 1 si et seulement si chaque bacterie est suivie de bout en bout
    sous un seul numero, sans rien de faux.
  - par trajectoire vraie: couverture (part de ses images ou elle est retrouvee), nombre de
    trajectoires suivies qui la portent, interruptions (retrouvee, perdue, retrouvee),
    changements d'identite. Bien suivie: couverture >= 80 %, perdue: <= 20 %.
  - par trajectoire suivie: part de ses points appariee a une bacterie. Moins de 50 %:
    fausse trajectoire. Une fausse trajectoire est un fantome si, a ses images, une
    bacterie vraie se trouve a moins de 1 um en XY et a 4 - 7,5 um en Z (en mediane).

Unites: micrometres et images, comme dynamique_bacteries.py.

Sorties: resultats/<film>/ (localisations, table de Link, appariements, une ligne par
trajectoire vraie et par trajectoire suivie, scores.json), et resultats/resume.csv.

Usage:
    python report_suivi_films_simules/validation_suivi.py --test          # sans GPU
    python report_suivi_films_simules/validation_suivi.py --localiser     # Locate puis tout
    python report_suivi_films_simules/validation_suivi.py                 # analyse seule
    python report_suivi_films_simules/validation_suivi.py --films replay_film_REF film_REF_N100

Author: Simon BECKER
License: GNU General Public License v3.0
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
FILMS = os.path.join(RACINE, "HOLOGRAM_DATA", "SIMULATION", "REPLAY FILM REF")
RESULTATS = os.path.join(ICI, "resultats")
SCRIPT_LOCATE = os.path.join(RACINE, "code_locate", "script_localisation_pipeline_local_MAD_CCL.py")

sys.path.insert(0, os.path.join(RACINE, "report_bacteria_dynamics"))
import dynamique_bacteries as dyn       # noqa: E402  (Link, fantomes, estimateurs de dynamique)

# --- appariement: tolerances du banc de detection (utils/benchmark_detection.py) ---
TOL_XY = 3.0     # um
TOL_Z = 5.0      # um

# --- scores ---
LONGUEUR_MIN = dyn.LONGUEUR_MIN   # 20 images: Link ne garde pas plus court
BIEN_SUIVIE = 0.8                 # couverture d'une trajectoire vraie
PERDUE = 0.2
PART_VRAIE_MIN = 0.5              # en dessous, une trajectoire suivie est fausse

# --- le fond ---
# Les films simules n'ont pas de fond fixe (fond plat + bruit). Diviser par l'hologramme
# moyen de 100 images n'enleve donc rien d'utile, mais y laisse les franges des bacteries
# qui bougent peu (non-nageuses: ~2 um en 100 images), et la division les attenue ensuite
# dans chaque image. Sur le film reel, la moyenne porte sur des milliers d'images et cet
# effet est bien plus faible. "plat": hologramme moyen = valeur moyenne des images (la
# division ne fait que normaliser). "moyen": hologramme moyen des 100 images, comme Locate.
FOND_DEFAUT = "plat"


# ============================================================ 1. Locate (carte graphique)

def localiser(film, sortie, fond):
    """Lance le script Locate hors interface sur le film; ecrit sortie/localisations.csv."""
    from PIL import Image

    dossier = os.path.join(FILMS, film)
    chemin_csv = os.path.join(sortie, "localisations.csv")
    chemin_moyen = os.path.join(sortie, "fond_{}.npy".format(fond))

    if fond == "plat":
        images = sorted(f for f in os.listdir(dossier) if f.lower().endswith(".bmp"))
        moyenne = np.mean([np.asarray(Image.open(os.path.join(dossier, f)), dtype=np.float64).mean()
                           for f in images])
        np.save(chemin_moyen, np.full((1024, 1024), moyenne, dtype=np.float32))
    # fond "moyen": le script le calcule lui-meme et l'ecrit a chemin_moyen

    remplacements = {
        "path = os.path.join(project_root, 'HOLOGRAM_DATA', 'REEL', 'bacteria 1')\n": "path = {!r}\n".format(dossier),
        "result_filename = os.path.join(path, 'result_local_MAD_CCL.csv')\n":
            "result_filename = {!r}\n".format(chemin_csv),
        "chemin_cache = os.path.join(path, 'mean', 'mean_holo.npy')\n":
            "chemin_cache = {!r}\n".format(chemin_moyen),
    }
    with open(SCRIPT_LOCATE, encoding="utf-8") as f:
        texte = f.read()
    for avant, apres in remplacements.items():
        if texte.count(avant) != 1:
            raise RuntimeError("ligne introuvable dans {}: {!r}".format(SCRIPT_LOCATE, avant))
        texte = texte.replace(avant, apres)
    sys.path.insert(0, os.path.dirname(SCRIPT_LOCATE))
    exec(compile(texte, SCRIPT_LOCATE, "exec"), {"__name__": "__main__", "__file__": SCRIPT_LOCATE})
    return chemin_csv


# ============================================================ 2. lecture et Link

def lire_verite(film):
    """Points vrais: traj, t, x, y, z (um), nageuse."""
    v = pd.read_csv(os.path.join(FILMS, film, "verite_terrain.csv"))
    return pd.DataFrame(dict(traj=v["TRAJECTORY NUMBER"].astype(int),
                             t=v["HOLOGRAM NUMBER"].astype(int),
                             x=v["X POSITION (m)"] * 1e6,
                             y=v["Y POSITION (m)"] * 1e6,
                             z=v["Z POSITION (m)"] * 1e6,
                             nageuse=v["SWIMMER"].astype(str).str.lower() == "true"))


def lire_detections(chemin_csv):
    """Detections de Locate avant Link: t, x, y, z (um)."""
    d = pd.read_csv(chemin_csv)
    d = d[d["OBJECT NUMBER"] != 0]              # lignes vides des anciennes versions
    return pd.DataFrame(dict(t=d["HOLOGRAM NUMBER"].astype(int),
                             x=d["X POSITION (m)"] * 1e6,
                             y=d["Y POSITION (m)"] * 1e6,
                             z=d["Z POSITION (m)"] * 1e6))


def lier(chemin_csv, sortie):
    """Link comme pour le film reel; rend (points lies, numeros des fantomes retires)."""
    _, points = dyn.lier(chemin_csv, sortie)
    paires = dyn.fantomes(points)
    retirees = sorted({fantome for _, fantome in paires})
    return points, retirees


# ============================================================ 3. appariement

def couts(vrai, suivi):
    """Matrice des couts dXY + dZ entre deux nuages d'une meme image; inf hors tolerance."""
    dxy = np.hypot(vrai[:, None, 0] - suivi[None, :, 0], vrai[:, None, 1] - suivi[None, :, 1])
    dz = np.abs(vrai[:, None, 2] - suivi[None, :, 2])
    return np.where((dxy <= TOL_XY) & (dz <= TOL_Z), dxy + dz, np.inf)


def apparier_image(vrai, suivi):
    """Methode hongroise sous les tolerances: liste de couples (i vrai, j suivi)."""
    if len(vrai) == 0 or len(suivi) == 0:
        return []
    c = couts(vrai, suivi)
    fini = np.isfinite(c)
    if not fini.any():
        return []
    lignes, colonnes = linear_sum_assignment(np.where(fini, c, 1e9))
    return [(i, j) for i, j in zip(lignes, colonnes) if fini[i, j]]


def appariements(verite, suivi):
    """Appariement image par image. Rend un tableau: t, traj_vraie, traj_suivie (ou -1 pour
    une detection non liee), dx, dy, dz (suivi - vrai, um).

    suivi: colonnes t, x, y, z et, s'il y en a, traj."""
    lignes = []
    for t, v in verite.groupby("t"):
        s = suivi[suivi.t == t]
        V = v[["x", "y", "z"]].to_numpy()
        S = s[["x", "y", "z"]].to_numpy()
        traj_s = s.traj.to_numpy() if "traj" in s else np.full(len(s), -1)
        for i, j in apparier_image(V, S):
            d = S[j] - V[i]
            lignes.append((t, v.traj.iloc[i], traj_s[j], d[0], d[1], d[2]))
    return pd.DataFrame(lignes, columns=["t", "traj_vraie", "traj_suivie", "dx", "dy", "dz"])


# ============================================================ 4. scores

def idf1(verite, suivi):
    """IDF1 exact: IDTP = meilleure association une a une des trajectoires, chaque couple
    (vraie, suivie) comptant les images ou les deux sont sous la tolerance."""
    vraies = {k: n for n, k in enumerate(sorted(verite.traj.unique()))}
    suivies = {k: n for n, k in enumerate(sorted(suivi.traj.unique()))}
    commun = np.zeros((len(vraies), len(suivies)))
    for t, v in verite.groupby("t"):
        s = suivi[suivi.t == t]
        if len(s) == 0:
            continue
        i, j = np.nonzero(np.isfinite(couts(v[["x", "y", "z"]].to_numpy(), s[["x", "y", "z"]].to_numpy())))
        np.add.at(commun, ([vraies[a] for a in v.traj.to_numpy()[i]],
                           [suivies[b] for b in s.traj.to_numpy()[j]]), 1)
    lignes, colonnes = linear_sum_assignment(-commun)
    idtp = commun[lignes, colonnes].sum()
    return float(2 * idtp / (len(verite) + len(suivi))), int(idtp)


def par_trajectoire_vraie(verite, app):
    """Une ligne par trajectoire vraie: couverture, pistes, interruptions, changements d'id."""
    lignes = []
    trouve = app.set_index(["traj_vraie", "t"]).traj_suivie
    for k, g in verite.groupby("traj"):
        ids = [trouve.get((k, t), None) for t in sorted(g.t)]   # None: manquee a cette image
        retrouvee = [i is not None for i in ids]
        changements, dernier = 0, None
        for i in ids:
            if i is not None:
                if dernier is not None and i != dernier:
                    changements += 1
                dernier = i
        # une interruption = une perte suivie d'une reprise: un "10" une fois retires les
        # manques du debut et de la fin
        etats = "".join("1" if r else "0" for r in retrouvee).strip("0")
        interruptions = etats.count("10")
        lignes.append(dict(traj=k, n=len(g), nageuse=bool(g.nageuse.iloc[0]),
                           couverture=float(np.mean(retrouvee)),
                           pistes=len({i for i in ids if i is not None}),
                           interruptions=interruptions, changements_id=changements,
                           z_moyen=float(g.z.mean())))
    return pd.DataFrame(lignes)


def par_trajectoire_suivie(verite, suivi, app):
    """Une ligne par trajectoire suivie: part appariee, et fantome ou non si elle est fausse."""
    appariee = app.groupby("traj_suivie").size()
    lignes = []
    for k, g in suivi.groupby("traj"):
        part = appariee.get(k, 0) / len(g)
        fantome = False
        if part < PART_VRAIE_MIN:
            dxy, dz = [], []
            for t, x, y, z in g[["t", "x", "y", "z"]].itertuples(index=False):
                v = verite[verite.t == t]
                if len(v):
                    d = np.hypot(v.x - x, v.y - y).to_numpy()
                    m = np.argmin(d)
                    dxy.append(d[m])
                    dz.append(abs(v.z.iloc[m] - z))
            if dxy:
                fantome = bool(np.median(dxy) < 1.0 and 4.0 < np.median(dz) < 7.5)
        lignes.append(dict(traj=k, n=len(g), part_appariee=float(part),
                           fausse=bool(part < PART_VRAIE_MIN), fantome=fantome))
    return pd.DataFrame(lignes)


def scores_suivi(verite, suivi):
    """Tous les scores d'une sortie de Link (suivi: traj, t, x, y, z) contre la verite."""
    attendue = verite.groupby("traj").t.transform("size") >= LONGUEUR_MIN
    verite_attendue = verite[attendue]
    app = appariements(verite_attendue, suivi)
    vraies = par_trajectoire_vraie(verite_attendue, app)
    suivies = par_trajectoire_suivie(verite, suivi, app)
    score_idf1, idtp = idf1(verite_attendue, suivi)
    manques = len(verite_attendue) - len(app)
    fausses_alarmes = len(suivi) - len(app)
    changements = int(vraies.changements_id.sum())
    resultat = dict(
        trajectoires_vraies_attendues=int(len(vraies)),
        trajectoires_suivies=int(len(suivies)),
        points_vrais=int(len(verite_attendue)), points_suivis=int(len(suivi)),
        rappel_points=float(len(app) / len(verite_attendue)),
        precision_points=float(len(app) / len(suivi)) if len(suivi) else float("nan"),
        MOTA=float(1 - (manques + fausses_alarmes + changements) / len(verite_attendue)),
        IDF1=score_idf1, IDTP=idtp,
        changements_id=changements,
        interruptions=int(vraies.interruptions.sum()),
        bien_suivies=float((vraies.couverture >= BIEN_SUIVIE).mean()),
        perdues=float((vraies.couverture <= PERDUE).mean()),
        une_seule_piste=float((vraies.pistes == 1).mean()),
        pistes_par_trajectoire_vraie=float(vraies.pistes[vraies.pistes > 0].mean()),
        fausses_trajectoires=int(suivies.fausse.sum()),
        dont_fantomes=int(suivies.fantome.sum()),
        biais_um=dict(x=float(app.dx.mean()), y=float(app.dy.mean()), z=float(app.dz.mean())),
        ecart_type_um=dict(x=float(app.dx.std()), y=float(app.dy.std()), z=float(app.dz.std())),
    )
    return resultat, app, vraies, suivies


def scores_detection(verite, detections):
    """Rappel et precision des detections de Locate, avant Link (toute la verite)."""
    app = appariements(verite, detections)
    return dict(detections=int(len(detections)), points_vrais=int(len(verite)),
                rappel=float(len(app) / len(verite)),
                precision=float(len(app) / len(detections)) if len(detections) else float("nan"))


# ============================================================ 5. dynamique

def dynamique(points):
    """Resume de la dynamique, avec les estimateurs de dynamique_bacteries.

    points: traj, t, x, y, z (um). Les trajectoires de moins de LONGUEUR_MIN points sont
    ecartees, comme Link le fait."""
    n = points.groupby("traj").t.transform("size")
    par, lisses = dyn.analyser(points[n >= LONGUEUR_MIN])
    nag, non = par[par.nageuse], par[~par.nageuse]
    try:
        D_r = float(dyn.persistance(lisses, nag.traj.to_numpy())[4])
    except (RuntimeError, ValueError, TypeError):    # trop peu de nageuses pour l'ajustement
        D_r = float("nan")
    med = lambda s: float(np.nanmedian(s)) if len(s) else float("nan")
    return dict(trajectoires=int(len(par)),
                part_nageuses=float(par.nageuse.mean()),
                vitesse_nage_um_par_image=med(nag.v),
                inclinaison_nage_deg=med(nag.inclinaison_deg),
                D_xy_non_nageuses=med(non.D_xy), D_z_non_nageuses=med(non.D_z),
                D_r_rad2_par_image=D_r,
                sigma_xy_um=med(par.sigma_xy), sigma_z_um=med(par.sigma_z))


# ============================================================ un film

def analyser_film(film, localiser_avant, fond):
    sortie = os.path.join(RESULTATS, film)
    os.makedirs(sortie, exist_ok=True)
    chemin_csv = os.path.join(sortie, "localisations.csv")
    if localiser_avant:
        localiser(film, sortie, fond)
        with open(os.path.join(sortie, "fond.txt"), "w", encoding="utf-8") as f:
            f.write(fond + "\n")
    if not os.path.exists(chemin_csv):
        print("{}: pas de localisations ({}), relancer avec --localiser".format(film, chemin_csv))
        return None
    return evaluer(film, chemin_csv, sortie)


def evaluer(film, chemin_csv, sortie):
    """Link puis tous les scores, pour un CSV de localisation du film (format de Locate).

    Separe de analyser_film pour servir a d'autres localisations que celles du script
    Locate, par exemple report_mad_adaptatif/etude_mad_adaptatif.py (partie films)."""
    os.makedirs(sortie, exist_ok=True)
    verite = lire_verite(film)
    detections = lire_detections(chemin_csv)
    points, retirees = lier(chemin_csv, sortie)

    resume = dict(film=film, detection=scores_detection(verite, detections),
                  fantomes_retires_par_la_regle=len(retirees))
    variantes = {"link": points, "link_sans_fantomes": points[~points.traj.isin(retirees)]}
    for nom, suivi in variantes.items():
        s, app, vraies, suivies = scores_suivi(verite, suivi)
        app.to_csv(os.path.join(sortie, "appariements_{}.csv".format(nom)), index=False)
        vraies.to_csv(os.path.join(sortie, "trajectoires_vraies_{}.csv".format(nom)), index=False)
        suivies.to_csv(os.path.join(sortie, "trajectoires_suivies_{}.csv".format(nom)), index=False)
        resume[nom] = s
        if nom == "link":
            # la regle des fantomes a-t-elle retire de vraies fausses trajectoires ?
            fausse = suivies.set_index("traj").fausse
            resume["fantomes_retires_qui_etaient_faux"] = int(sum(fausse.get(k, False) for k in retirees))

    resume["dynamique_verite"] = dynamique(verite)
    resume["dynamique_suivi"] = dynamique(variantes["link_sans_fantomes"])
    with open(os.path.join(sortie, "scores.json"), "w", encoding="utf-8") as f:
        json.dump(resume, f, indent=1, ensure_ascii=False)
    return resume


def ligne_resume(r):
    """Une ligne de resultats/resume.csv."""
    s, d = r["link_sans_fantomes"], r["detection"]
    dv, ds = r["dynamique_verite"], r["dynamique_suivi"]
    return dict(film=r["film"], rappel_detection=d["rappel"], precision_detection=d["precision"],
                IDF1_link=r["link"]["IDF1"], IDF1=s["IDF1"], MOTA=s["MOTA"],
                bien_suivies=s["bien_suivies"], perdues=s["perdues"], une_seule_piste=s["une_seule_piste"],
                changements_id=s["changements_id"], interruptions=s["interruptions"],
                fausses_trajectoires=s["fausses_trajectoires"], dont_fantomes=s["dont_fantomes"],
                fantomes_retires=r["fantomes_retires_par_la_regle"],
                fantomes_retires_faux=r["fantomes_retires_qui_etaient_faux"],
                nageuses_vrai=dv["part_nageuses"], nageuses_mesure=ds["part_nageuses"],
                vitesse_vrai=dv["vitesse_nage_um_par_image"], vitesse_mesure=ds["vitesse_nage_um_par_image"],
                D_xy_vrai=dv["D_xy_non_nageuses"], D_xy_mesure=ds["D_xy_non_nageuses"],
                D_z_vrai=dv["D_z_non_nageuses"], D_z_mesure=ds["D_z_non_nageuses"])


# ============================================================ test sans GPU

def tester():
    """Verifie les scores sur des copies abimees de la verite, aux effets connus d'avance."""
    rng = np.random.default_rng(0)
    film = sorted(f for f in os.listdir(FILMS) if os.path.exists(os.path.join(FILMS, f, "verite_terrain.csv")))[0]
    print("verite de", film)
    verite = lire_verite(film)
    attendue = verite[verite.groupby("traj").t.transform("size") >= LONGUEUR_MIN]
    ok = True

    def verifie(nom, condition, valeur):
        nonlocal ok
        ok &= bool(condition)
        print("  [{}] {}: {}".format("ok" if condition else "ECHEC", nom, valeur))

    print("1. verite contre elle-meme")
    s = scores_suivi(verite, attendue.copy())[0]
    verifie("IDF1 = 1", abs(s["IDF1"] - 1) < 1e-12, s["IDF1"])
    verifie("MOTA = 1", abs(s["MOTA"] - 1) < 1e-12, s["MOTA"])
    verifie("aucun changement d'identite", s["changements_id"] == 0, s["changements_id"])

    print("2. bruit de position 0,2 um en XY, 0,4 um en Z: tout reste apparie")
    b = attendue.copy()
    b[["x", "y"]] += rng.normal(0, 0.2, (len(b), 2))
    b["z"] += rng.normal(0, 0.4, len(b))
    s = scores_suivi(verite, b)[0]
    verifie("IDF1 > 0,999", s["IDF1"] > 0.999, s["IDF1"])
    verifie("ecart-type Z ~ 0,4 um", abs(s["ecart_type_um"]["z"] - 0.4) < 0.03, s["ecart_type_um"]["z"])

    print("3. une trajectoire coupee en deux numeros a mi-parcours")
    k = attendue.traj.value_counts().index[0]
    c = attendue.copy()
    milieu = c[c.traj == k].t.median()
    c.loc[(c.traj == k) & (c.t > milieu), "traj"] = 10 ** 6
    s, _, vraies, _ = scores_suivi(verite, c)
    verifie("1 changement d'identite", s["changements_id"] == 1, s["changements_id"])
    verifie("2 pistes pour cette trajectoire", int(vraies.set_index("traj").pistes[k]) == 2,
            int(vraies.set_index("traj").pistes[k]))
    verifie("IDF1 < 1", s["IDF1"] < 1, s["IDF1"])

    print("4. deux trajectoires qui echangent leurs numeros au milieu")
    a, b2 = attendue.traj.value_counts().index[1:3]
    e = attendue.copy()
    communs = sorted(set(e[e.traj == a].t) & set(e[e.traj == b2].t))
    t_ech = communs[len(communs) // 2]
    ia, ib = (e.traj == a) & (e.t >= t_ech), (e.traj == b2) & (e.t >= t_ech)
    e.loc[ia, "traj"], e.loc[ib, "traj"] = b2, a
    s = scores_suivi(verite, e)[0]
    verifie("2 changements d'identite", s["changements_id"] == 2, s["changements_id"])

    print("5. un trou de 10 images dans une trajectoire")
    k3 = attendue.traj.value_counts().index[3]
    tk = sorted(attendue[attendue.traj == k3].t)
    trou = attendue[~((attendue.traj == k3) & attendue.t.isin(tk[20:30]))]
    s, _, vraies, _ = scores_suivi(verite, trou)
    verifie("1 interruption", s["interruptions"] == 1, s["interruptions"])
    verifie("couverture 1 - 10/n", abs(vraies.set_index("traj").couverture[k3] - (1 - 10 / len(tk))) < 1e-12,
            vraies.set_index("traj").couverture[k3])

    print("6. fantomes: 5 trajectoires recopiees a +5,5 um en Z, et 3 trajectoires aleatoires")
    f = attendue.copy()
    copies = []
    for n, k in enumerate(attendue.traj.unique()[:5]):
        g = attendue[attendue.traj == k].copy()
        g["traj"], g["z"] = 2 * 10 ** 6 + n, g.z + 5.5
        copies.append(g)
    for n in range(3):
        copies.append(pd.DataFrame(dict(traj=3 * 10 ** 6 + n, t=np.arange(1, 31), x=rng.uniform(0, 179, 30),
                                        y=rng.uniform(0, 179, 30), z=rng.uniform(0, 110, 30))))
    f = pd.concat([f] + copies, ignore_index=True)
    s = scores_suivi(verite, f)[0]
    verifie("8 fausses trajectoires", s["fausses_trajectoires"] == 8, s["fausses_trajectoires"])
    verifie("dont 5 fantomes", s["dont_fantomes"] == 5, s["dont_fantomes"])
    # la regle de dynamique_bacteries doit retrouver les 5 copies (elle compare les voxels)
    pts = f.copy()
    pts["voxels"] = np.where(pts.traj >= 2 * 10 ** 6, 50, 100)
    retirees = {b for _, b in dyn.fantomes(pts)}
    copies_attendues = {2 * 10 ** 6 + n for n in range(5)}
    verifie("la regle des fantomes retire les 5 copies, et rien d'autre", retirees == copies_attendues,
            sorted(retirees))

    print("7. dynamique de la verite contre elle-meme bruitee (estimateurs inchanges)")
    dv = dynamique(verite)
    print("  ", json.dumps(dv, ensure_ascii=False))
    print("\n{}".format("TOUS LES TESTS PASSENT" if ok else "AU MOINS UN TEST ECHOUE"))
    return ok


# ============================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--films", nargs="+", help="noms des dossiers de HOLOGRAM_DATA/SIMULATION/REPLAY FILM REF (defaut: tous)")
    ap.add_argument("--localiser", action="store_true", help="lancer Locate avant (carte graphique)")
    ap.add_argument("--fond", choices=("plat", "moyen"), default=FOND_DEFAUT)
    ap.add_argument("--test", action="store_true", help="tests des scores, sans GPU")
    args = ap.parse_args()

    if args.test:
        sys.exit(0 if tester() else 1)

    films = args.films or sorted(f for f in os.listdir(FILMS)
                                 if os.path.exists(os.path.join(FILMS, f, "verite_terrain.csv")))
    lignes = []
    for film in films:
        print("=" * 20, film)
        r = analyser_film(film, args.localiser, args.fond)
        if r is not None:
            lignes.append(ligne_resume(r))
            print(json.dumps(lignes[-1], ensure_ascii=False))
    if lignes:
        pd.DataFrame(lignes).to_csv(os.path.join(RESULTATS, "resume.csv"), index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
