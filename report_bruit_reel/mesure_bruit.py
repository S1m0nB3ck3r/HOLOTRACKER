# -*- coding: utf-8 -*-

"""
Filename: mesure_bruit.py

Description:
Fond et bruit des hologrammes REELS de Film REF 2, compares a ceux des films SIMULES
(SIMU FILM STATISTIQUE), apres la normalisation de Locate: chaque hologramme est divise par
l'hologramme moyen du film. Question: le bruit des simulations (bruit blanc gaussien additif
d'ecart-type 0,015 du fond, fond parfaitement uniforme) est-il realiste?

Jeux:
  reel   HOLOGRAM_DATA/REEL/bacteria2/1, 2, 3: trois fenetres de 100 images de Film REF 2,
         divisees par l'hologramme moyen du film complet (3000 images, mean/mean_holo.npy);
         aussi divisees par la moyenne des 100 images de la fenetre ("moyenne locale");
  simule HOLOGRAM_DATA/SIMULATION/SIMU FILM STATISTIQUE/SIMU_STAT_N050, N100, N200, divises
         par la moyenne de leurs 100 images (ce que fait le CLI).

Notations: I_t l'hologramme brut, M l'hologramme moyen, R_t = I_t / M, normalise par sa
moyenne (les fluctuations globales d'eclairage sont mesurees a part). Ecart-type robuste:
1,4826 x MAD (insensible aux franges des objets, qui occupent peu de pixels).

Mesures (mediane sur les images):
  sigma_brut        ecart-type robuste de I_t / moyenne(I_t), avant division: le fond fixe
  sigma_residu      ecart-type robuste de R_t - 1: ce que Locate propage (franges + fond + bruit)
  sigma_statique    ecart-type robuste de moyenne_t(R_t) - 1: le residu fixe sur la fenetre
  sigma_temporel    ecart-type robuste de (R_t - R_t+1) / racine(2): ce qui change d'une image
                    a la suivante (bruit capteur, vibrations, objets qui bougent)
  corr_1px, corr_2px  correlation de R_t - R_t+1 avec elle-meme decalee de 1 et 2 pixels (X et
                    Y moyennes): 0 pour un bruit blanc
  fluct_globale     ecart-type relatif de la moyenne de I_t d'une image a l'autre
  bruit selon le niveau: sigma_temporel en niveaux de gris bruts par classe de M (bruit de
                    photons si la variance croit avec le niveau)
  spectre radial    densite spectrale de puissance de R_t - 1 et de R_t - R_t+1, selon le rayon
                    en pixels de Fourier (memes unites que les filtres passe-haut 15 et passe-bas
                    150 / 244 de Locate)

Sorties dans report_bruit_reel/: bruit_par_jeu.csv, bruit_selon_niveau.csv, spectres.csv,
spectres.png, bruit_selon_niveau.png, extraits.png (un extrait de R_t - 1 de chaque jeu).

Usage:
    python report_bruit_reel/mesure_bruit.py

Author: Simon BECKER
License: GNU General Public License v3.0
"""

import glob
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
sys.path.insert(0, os.path.join(RACINE, "utils"))
import style_figures as sf                  # traits et marqueurs lisibles en noir et blanc

REEL = os.path.join(RACINE, "HOLOGRAM_DATA", "REEL", "bacteria2")
REEL_1 = os.path.join(RACINE, "HOLOGRAM_DATA", "REEL", "bacteria 1")
# autres acquisitions avec la meme camera (1024 x 1024), hors depot: on prend leurs 100 premieres
# images, divisees par la moyenne de ces 100 images (pas d'hologramme moyen du film complet)
AUTRES = "C:/TRAVAIL/developpement/imagesHolo"
AUTRES_JEUX = ("1000im_manip3", "20um_bon_40X", "debit_100ul_stop_100hz", "Holo09_12_19/BMP",
               "Holo_17_12_19/Focal", "Holo_17_12_19/NF", "holo_BACT_01_07_2020/SimonBactos")
SIMU = os.path.join(RACINE, "HOLOGRAM_DATA", "SIMULATION", "SIMU FILM STATISTIQUE")
N = 1024
CLASSES_NIVEAU = np.array([0, 80, 100, 115, 125, 140, 160, 256])   # niveaux de gris de M


def ecart_type_robuste(x):
    x = np.asarray(x, dtype=np.float64).ravel()
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def lire(chemin):
    return np.asarray(Image.open(chemin), dtype=np.float32)


def spectre_radial(image):
    """Densite spectrale de puissance moyennee sur des anneaux de 1 pixel de Fourier."""
    f = np.fft.fftshift(np.fft.fft2(image - image.mean()))
    p = np.abs(f) ** 2 / image.size
    y, x = np.indices(p.shape)
    r = np.hypot(x - N // 2, y - N // 2).astype(int).ravel()
    return np.bincount(r, p.ravel()) / np.maximum(np.bincount(r), 1)


def correlation(d, decalage):
    """Correlation de d avec elle-meme decalee de 'decalage' pixels, moyenne de X et de Y."""
    c = []
    for a, b in ((d[:, :-decalage], d[:, decalage:]), (d[:-decalage, :], d[decalage:, :])):
        c.append(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    return float(np.mean(c))


def mesure(nom, chemins, M):
    """Toutes les mesures d'un jeu: chemins des 100 hologrammes, hologramme moyen M."""
    lignes, spectres_r, spectres_d = [], [], []
    niveaux = np.digitize(M, CLASSES_NIVEAU) - 1
    var_niveau = np.zeros(len(CLASSES_NIVEAU) - 1)
    n_niveau = 0
    moyennes, somme_R = [], np.zeros((N, N))
    precedent = None
    for i, c in enumerate(chemins):
        I = lire(c)
        moyennes.append(I.mean())
        R = I / M
        R /= R.mean()
        somme_R += R
        ligne = dict(sigma_brut=ecart_type_robuste(I / I.mean()), sigma_residu=ecart_type_robuste(R - 1))
        if precedent is not None:
            I_prec, R_prec = precedent
            d = (R - R_prec) / np.sqrt(2)
            ligne.update(sigma_temporel=ecart_type_robuste(d), corr_1px=correlation(d, 1),
                         corr_2px=correlation(d, 2))
            # bruit en niveaux de gris bruts selon le niveau du fond (classes de M)
            dg = (I - I_prec * I.mean() / I_prec.mean()) / np.sqrt(2)
            for k in range(len(var_niveau)):
                sel = niveaux == k
                if sel.sum() > 1000:
                    var_niveau[k] += ecart_type_robuste(dg[sel]) ** 2
            n_niveau += 1
            if i % 10 == 0:
                spectres_d.append(spectre_radial(d))
        if i % 10 == 0:
            spectres_r.append(spectre_radial(R - 1))
        lignes.append(ligne)
        precedent = (I, R)
    t = pd.DataFrame(lignes)
    # coupure du spectre (ouverture numerique effective): dernier rayon ou la DSP de R - 1 depasse
    # deux fois son plancher (mediane des rayons 400 a 500, ou il n'y a que du bruit)
    dsp = np.mean(spectres_r, axis=0)[:N // 2]
    plancher = np.median(dsp[400:500])
    coupure = int(np.nonzero(dsp[:400] > 2 * plancher)[0].max())
    resume = dict(jeu=nom, images=len(chemins), coupure_px=coupure,
                  ON_effective=coupure * 0.66 / (N * 0.175), plancher_dsp=float(plancher),
                  **t.median().to_dict(),
                  sigma_statique=ecart_type_robuste(somme_R / len(chemins) - 1),
                  fluct_globale=float(np.std(moyennes) / np.mean(moyennes)),
                  gris_moyen=float(np.mean(moyennes)))
    niveau = pd.DataFrame(dict(jeu=nom, niveau_min=CLASSES_NIVEAU[:-1], niveau_max=CLASSES_NIVEAU[1:],
                               pixels=np.bincount(niveaux.ravel(), minlength=len(CLASSES_NIVEAU))[:-1],
                               sigma_gris=np.sqrt(var_niveau / max(n_niveau, 1))))
    spectre = pd.DataFrame(dict(jeu=nom, rayon_px=np.arange(N // 2),
                                dsp_residu=np.mean(spectres_r, axis=0)[:N // 2],
                                dsp_temporel=np.mean(spectres_d, axis=0)[:N // 2]))
    return resume, niveau, spectre, R - 1


def jeux():
    """(nom, chemins des hologrammes, hologramme moyen) de chaque jeu."""
    out = []
    for f in ("1", "2", "3"):
        chemins = sorted(glob.glob(os.path.join(REEL, f, "*.bmp")))
        M_film = np.load(os.path.join(REEL, f, "mean", "mean_holo.npy")).astype(np.float32)
        out.append(("reel fenetre {}".format(f), chemins, M_film))
        if f == "1":                         # la meme fenetre, moyenne de ses seules 100 images
            M_local = np.mean([lire(c) for c in chemins], axis=0)
            out.append(("reel fenetre 1, moyenne locale", chemins, M_local))
    chemins = sorted(glob.glob(os.path.join(REEL_1, "*.bmp")))
    out.append(("reel bacteria 1", chemins, np.load(os.path.join(REEL_1, "mean", "mean_holo.npy"))
                .astype(np.float32)))
    for jeu in AUTRES_JEUX:
        chemins = sorted(glob.glob(os.path.join(AUTRES, jeu, "*.bmp")))[:100]
        if chemins:
            out.append(("autre " + jeu.split("/")[0] + ("/" + jeu.split("/")[1] if "/" in jeu else ""),
                        chemins, np.mean([lire(c) for c in chemins], axis=0)))
    for n in ("050", "100", "200"):
        chemins = sorted(glob.glob(os.path.join(SIMU, "SIMU_STAT_N" + n, "holo_*.bmp")))
        M = np.mean([lire(c) for c in chemins], axis=0)
        out.append(("simule N" + n, chemins, M))
    return out


def figures(spectres, niveaux, extraits):
    styles = {}
    for i, nom in enumerate(spectres.jeu.unique()):
        styles[nom] = sf.style_serie(i)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, col, titre in ((axes[0], "dsp_residu", "R - 1 (what Locate propagates)"),
                           (axes[1], "dsp_temporel", "(R_t - R_t+1) / sqrt 2 (frame-to-frame change)")):
        for nom, s in spectres.groupby("jeu", sort=False):
            s = s[s.rayon_px >= 1]
            ax.plot(s.rayon_px, s[col], label=nom, markevery=40, ms=4, lw=1, **styles[nom])
        for r, texte in ((15, "HP 15"), (150, "LP 150"), (244, "LP 244 (NA 0.9)")):
            ax.axvline(r, color="0.6", lw=0.8)
            ax.text(r, 0.98, texte, rotation=90, va="top", ha="right", fontsize=7,
                    transform=ax.get_xaxis_transform())
        ax.set_yscale("log")
        ax.set_xlabel("radius in Fourier pixels")
        ax.set_ylabel("power spectral density")
        ax.set_title(titre, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.1, -0.15), ncol=4, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(ICI, "spectres.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.2))
    for nom, s in niveaux.groupby("jeu", sort=False):
        s = s[s.pixels > 1000]
        centre = (s.niveau_min + s.niveau_max.clip(upper=200)) / 2
        ax.plot(centre, s.sigma_gris ** 2, label=nom, ms=5, **styles[nom])
    ax.set_xlabel("mean hologram grey level")
    ax.set_ylabel("frame-to-frame noise variance (grey levels$^2$)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(ICI, "bruit_selon_niveau.png"), dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(extraits), figsize=(3.2 * len(extraits), 3.4))
    for ax, (nom, r) in zip(axes, extraits):
        ax.imshow(r[384:640, 384:640], cmap="gray", vmin=-0.1, vmax=0.1)
        ax.set_title(nom, fontsize=8)
        ax.axis("off")
    fig.suptitle("R - 1, central 256 x 256 pixels (44.8 um), grey scale -0.1 ... +0.1")
    fig.tight_layout()
    fig.savefig(os.path.join(ICI, "extraits.png"), dpi=130)
    plt.close(fig)


def main():
    resumes, niveaux, spectres, extraits = [], [], [], []
    for nom, chemins, M in jeux():
        r, n, s, e = mesure(nom, chemins, M)
        resumes.append(r)
        niveaux.append(n)
        spectres.append(s)
        extraits.append((nom, e))
        print(nom, "fait", flush=True)
    resumes = pd.DataFrame(resumes)
    niveaux, spectres = pd.concat(niveaux), pd.concat(spectres)
    resumes.to_csv(os.path.join(ICI, "bruit_par_jeu.csv"), index=False)
    niveaux.to_csv(os.path.join(ICI, "bruit_selon_niveau.csv"), index=False)
    spectres.to_csv(os.path.join(ICI, "spectres.csv"), index=False)
    figures(spectres, niveaux, extraits)
    pd.set_option("display.width", 250)
    print(resumes.round(4).to_string(index=False))
    print(niveaux.round(3).to_string(index=False))
    # puissance du residu par bande de rayons de Fourier, rapportee au simule N050
    bandes = [(1, 15), (15, 50), (50, 150), (150, 244), (244, 362), (362, 512)]
    lignes = []
    for nom, s in spectres.groupby("jeu", sort=False):
        lignes.append(dict(jeu=nom, **{"{}-{}".format(a, b): s[(s.rayon_px >= a) & (s.rayon_px < b)]
                                       .dsp_temporel.mean() for a, b in bandes}))
    print("DSP du changement d'une image a l'autre, par bande de rayon de Fourier")
    print(pd.DataFrame(lignes).to_string(index=False, float_format="{:.2e}".format))


if __name__ == "__main__":
    main()
