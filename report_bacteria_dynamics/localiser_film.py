# -*- coding: utf-8 -*-

"""
Filename: localiser_film.py

Description:
Lance HoloTracker Locate hors interface (code_locate/script_localisation_pipeline_local_MAD_CCL.py,
la combinaison du GUI) sur un autre film que 'HOLOGRAM_DATA/REEL/bacteria 1', sans modifier le script: son
texte est lu, seules les deux lignes qui fixent le dossier du film et le fichier de resultat
sont remplacees, puis il est execute tel quel. Memes reglages que pour le film reel, donc.

Sert a passer les films simules (HOLOGRAM_DATA/SIMULATION/REPLAY FILM REF/<film>) dans la meme chaine que le film
reel, puis dynamique_bacteries.py sur le CSV obtenu.

Usage:
    python report_bacteria_dynamics/localiser_film.py <dossier du film> <csv de sortie>

Author: Simon BECKER
License: GNU General Public License v3.0
"""

import os
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(os.path.dirname(ICI), "code_locate", "script_localisation_pipeline_local_MAD_CCL.py")

LIGNE_DOSSIER = "path = os.path.join(project_root, 'HOLOGRAM_DATA', 'REEL', 'bacteria 1')\n"
LIGNE_RESULTAT = "result_filename = os.path.join(path, 'result_local_MAD_CCL.csv')\n"


def main():
    dossier, resultat = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    with open(SCRIPT, encoding="utf-8") as f:
        texte = f.read()
    for ligne in (LIGNE_DOSSIER, LIGNE_RESULTAT):
        if texte.count(ligne) != 1:
            raise RuntimeError("ligne introuvable dans {}: {!r}".format(SCRIPT, ligne))
    texte = texte.replace(LIGNE_DOSSIER, "path = {!r}\n".format(dossier))
    texte = texte.replace(LIGNE_RESULTAT, "result_filename = {!r}\n".format(resultat))
    sys.path.insert(0, os.path.dirname(SCRIPT))
    exec(compile(texte, SCRIPT, "exec"), {"__name__": "__main__", "__file__": SCRIPT})


if __name__ == "__main__":
    main()
