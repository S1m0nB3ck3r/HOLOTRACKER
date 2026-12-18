# -*- coding: utf-8 -*-

"""
Filename: creer_fonds_structures.py

Description:
Jeu de FONDS STRUCTURES tires des films reels bacteria 1 (Film REF) et bacteria2 (Film REF 2,
trois fenetres de 100 images): des fonds d'hologramme realistes, a multiplier par des hologrammes
simules sans fond (fond = 1), pour que les simulations aient le fond d'un vrai film (motif fixe
des poussieres et des optiques, sa derive lente, ses vibrations) au lieu d'un fond uniforme.

Fond de l'image t: mediane temporelle des images brutes t - DEMI ... t + DEMI (fenetre glissante
de 2 DEMI + 1 = 21 images, raccourcie aux extremites). La mediane
  - garde ce qui varie lentement: motif fixe, derive, vibrations lentes;
  - retire ce qui passe: les nageuses (~1 um/image, 21 um en 21 images) et l'essentiel du
    bruit des pixels (le generateur ajoute ensuite un bruit au niveau reel, report_bruit_reel/
    RAPPORT.md);
  - GARDE les bacteries immobiles ou presque (les non-nageuses diffusent de ~0,4 um en
    21 images): elles font partie du fond. Une fois l'hologramme compose divise par sa moyenne
    temporelle, elles s'effacent presque, mais leur lent deplacement laisse un residu,
    comme dans un vrai film. Ce sont de vrais objets sans verite terrain: a reperer (Locate sur
    les fonds) pour ne pas les compter comme fausses detections.
La mediane de 21 entiers est un entier: les BMP 8 bits sont exacts.

Sortie: HOLOGRAM_DATA/REEL/FONDS_STRUCTURES/<source>/fond_000.bmp ... fond_099.bmp, et
fonds.json (sources, fenetre, statistiques de controle). Controle, pour chaque source:
  sigma_fond          ecart-type robuste de B_t / moyenne_t(B) - 1 (le residu que garde Locate
                      apres division par la moyenne du film), mediane sur t
  sigma_variation     ecart-type de (B_t+1 - B_t) / moyenne: le fond change-t-il vite?
  sigma_reste         ecart-type robuste de I_t / B_t - 1: ce que le fond ne contient pas
                      (bruit, nageuses), a comparer au sigma_temporel du film

Usage:
    python report_bruit_reel/creer_fonds_structures.py

Author: Simon BECKER
License: GNU General Public License v3.0
"""

import glob
import json
import os

import numpy as np
from PIL import Image

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
REEL = os.path.join(RACINE, "HOLOGRAM_DATA", "REEL")
SORTIE = os.path.join(REEL, "FONDS_STRUCTURES")
SOURCES = {"bacteria_1": os.path.join(REEL, "bacteria 1"),
           "bacteria2_1": os.path.join(REEL, "bacteria2", "1"),
           "bacteria2_2": os.path.join(REEL, "bacteria2", "2"),
           "bacteria2_3": os.path.join(REEL, "bacteria2", "3")}
DEMI = 10                     # fenetre glissante de 21 images


def ecart_type_robuste(x):
    x = np.asarray(x, dtype=np.float64).ravel()
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def main():
    bilan = dict(fenetre_images=2 * DEMI + 1, methode="mediane temporelle glissante des images brutes",
                 sources={})
    for nom, dossier in SOURCES.items():
        chemins = sorted(glob.glob(os.path.join(dossier, "*.bmp")))
        I = np.stack([np.asarray(Image.open(c), dtype=np.uint8) for c in chemins])
        sortie = os.path.join(SORTIE, nom)
        os.makedirs(sortie, exist_ok=True)
        B = np.empty_like(I)
        for t in range(len(I)):
            a, b = max(0, t - DEMI), min(len(I), t + DEMI + 1)
            if (b - a) % 2 == 0:              # nombre impair d'images: mediane entiere
                b -= 1 if b - a > 1 else 0
            B[t] = np.median(I[a:b], axis=0).astype(np.uint8)
            Image.fromarray(B[t]).save(os.path.join(sortie, "fond_{:03d}.bmp".format(t)))
        Bf = B.astype(np.float32)
        moyenne = Bf.mean(axis=0)
        sigma_fond = np.median([ecart_type_robuste(Bf[t] / moyenne - 1) for t in range(0, len(B), 5)])
        sigma_var = np.median([np.std((Bf[t + 1] - Bf[t]) / moyenne)    # pas robuste: la plupart des
                                                                          # pixels ne changent pas
                               for t in range(0, len(B) - 1, 5)])
        sigma_reste = np.median([ecart_type_robuste(I[t] / np.maximum(Bf[t], 1) - 1)
                                 for t in range(0, len(B), 5)])
        bilan["sources"][nom] = dict(dossier=os.path.relpath(dossier, RACINE).replace("\\", "/"),
                                     images=len(B), premiere=os.path.basename(chemins[0]),
                                     gris_moyen=float(Bf.mean()), sigma_brut=float(ecart_type_robuste(Bf[0] / Bf[0].mean() - 1)),
                                     sigma_fond=float(sigma_fond), sigma_variation=float(sigma_var),
                                     sigma_reste=float(sigma_reste))
        print(nom, {k: round(v, 4) if isinstance(v, float) else v for k, v in bilan["sources"][nom].items()},
              flush=True)
    with open(os.path.join(SORTIE, "fonds.json"), "w", encoding="utf-8") as fp:
        json.dump(bilan, fp, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
