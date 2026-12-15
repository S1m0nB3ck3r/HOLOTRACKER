# -*- coding: utf-8 -*-
"""
Regenere le jeu HOLOGRAM_DATA/SIMULATION/SPHERE_PSP: billes de polystyrene de 1,9 um.

Le jeu sert au benchmark de detection sur des billes (benchmark.py --simu ...SPHERE_PSP),
pour verifier que le pipeline regle sur les bacteries marche aussi sur un autre objet, celui
de l'experience sur le mouvement brownien (billes de 2 um nominales).

Geometrie identique a celle du jeu BACTERIA, pour que les deux benchmarks se comparent:
    10 densites N = 10 ... 500, 10 hologrammes chacune
    volume 179,2 x 179,2 x 100 um, a 20 um du plan de focus de la camera (objets entre 20 et
    120 um, distance_volume_camera = 20 um). L'ancien jeu (2026-12-05) partait de 0 um: les
    billes les plus proches avaient un pic de focus tronque par le debut de la reconstruction.
    pixel 7 um, x40, 660 nm, milieu 1,33, bruit capteur 1,5 %, masque sur-echantillonne 4 x 4
Bille: rayon 0,95 um, indice 1,58.

Le simulateur est celui du depot Simu-Bacteria-Holograms ("simu holo sphere with GUI",
processor_simu_sphere.py), appele directement: generate_hologram ecrit les fichiers dans les
dossiers qu'on lui donne. On ecrit d'abord dans SPHERE_PSP_nouveau/, puis on remplace
SPHERE_PSP/ une fois toutes les densites faites: une interruption ne detruit pas l'ancien jeu.

Usage:
    python report_benchmark/generer_spheres_psp.py

Author: Simon BECKER
License: GNU General Public License v3.0
"""
import json
import os
import shutil
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
SIMULATEUR = os.path.join(os.path.dirname(RACINE), "Simu-Bacteria-Holograms",
                          "simu holo sphere with GUI")
sys.path.insert(0, SIMULATEUR)
import processor_simu_sphere as simu        # noqa: E402

SORTIE = os.path.join(RACINE, "HOLOGRAM_DATA", "SIMULATION", "SPHERE_PSP")
TEMPORAIRE = SORTIE + "_nouveau"
DENSITES = (10, 20, 30, 40, 50, 100, 200, 300, 400, 500)
NB_HOLOGRAMMES = 10

PARAMETRES = {
    "number_of_holograms": NB_HOLOGRAMMES,
    "holo_size_xy": 1024,
    "border": 512,
    "upscale_factor": 4,
    "upscale_factor_z": 4,
    "z_size": 200,
    "step_z": 0.5e-6,
    "distance_volume_camera": 20e-6,
    "index_milieu": 1.33,
    "index_sphere": 1.58,
    "rayon_min": 0.95e-6,
    "rayon_max": 0.95e-6,
    "pix_size": 7e-6,
    "grossissement": 40,
    "wavelength": 660e-9,
    "illumination_mean": 1.0,
    "sensor_noise_std_min": 0.015,
    "sensor_noise_std_max": 0.015,
    "save_hologram_bmp": True,          # seul format lu par le banc d'essai (2026-12-15)
    "save_hologram_tiff": False,
    "save_hologram_npy": False,
    "save_propagated_tiff": False,
    "save_propagated_npy": False,
    "save_segmentation_tiff": False,
    "save_segmentation_npy": False,
    "save_positions_csv": True,
    "save_holo_ref": False,
    "holo_ref_nb_planes": 1,
}


def main():
    if os.path.exists(TEMPORAIRE):
        shutil.rmtree(TEMPORAIRE)
    for n in DENSITES:
        dossier = os.path.join(TEMPORAIRE, "N{}".format(n))
        dirs = {"base": dossier}
        for nom in ("simulated_hologram", "binary_volume", "hologram_volume",
                    "object_positions"):
            dirs[nom] = os.path.join(dossier, nom)
            os.makedirs(dirs[nom])
        dirs["holo_ref"] = os.path.join(dossier, "holo_ref")
        parametres = dict(PARAMETRES, number_of_spheres=n, output_base_path=dossier)
        with open(os.path.join(dossier, "parameters_simu_sphere.json"), "w") as f:
            json.dump(parametres, f, indent=4)
        for i in range(NB_HOLOGRAMMES):
            simu.generate_hologram(parametres, i, dirs)
        print("N = {} fait".format(n), flush=True)

    with open(os.path.join(TEMPORAIRE, "README_HOLOTRACKER.md"), "w", encoding="utf-8") as f:
        f.write("# SPHERE_PSP\n\nBilles de polystyrene, rayon 0,95 um, indice 1,58, milieu 1,33."
                "\nDensites N = {}, {} hologrammes chacune.\nObjets entre 20 et 120 um du plan "
                "de focus (distance_volume_camera = 20 um), comme le jeu BACTERIA.\nGenere par "
                "report_benchmark/generer_spheres_psp.py (simulateur processor_simu_sphere.py "
                "de Simu-Bacteria-Holograms).\n".format(
                    ", ".join(str(n) for n in DENSITES), NB_HOLOGRAMMES))

    if os.path.exists(SORTIE):
        shutil.rmtree(SORTIE)
    os.rename(TEMPORAIRE, SORTIE)
    print("jeu ecrit dans", SORTIE)


if __name__ == "__main__":
    main()
