# -*- coding: utf-8 -*-

"""
Filename: generer_bpm_sphere_unique.py

Description:
Hologrammes BPM d'une sphere unique, produits par le simulateur de Simu-Bacteria-Holograms
lui-meme (simu holo sphere with GUI/processor_simu_sphere.py, fonction generate_hologram),
sans en recopier le code: seul le tirage aleatoire des spheres est remplace par une sphere
placee a la position voulue, et le bruit capteur est mis a zero.

Ce script tourne dans son propre processus, lance par comparaison_bpm_mie.py: le simulateur
ajoute son dossier libs/ au chemin d'import, et ses modules propagation, traitement_holo...
portent les memes noms que ceux de HOLOTRACKER.

Geometrie du simulateur (lue dans processor_simu_sphere.py): BPM scalaire, une tranche de
step_z par plan; l'hologramme est le champ a la sortie du volume (distance_volume_camera = 0),
et z_position_m y est la distance entre l'objet et ce plan. La sphere est placee au centre du
champ, sur un point de la grille, a une distance zc multiple de step_z.

Sortie, pour chaque distance zc (en um), dans le dossier --sortie (defaut simulations_bpm/):
    <prefixe>bpm_z<zc>.npy            intensite normalisee par l'eclairage (fond = 1)
    <prefixe>parametres.json          les parametres passes au simulateur

Usage:
    python report_mie/generer_bpm_sphere_unique.py 10 20 40 60 80
    python report_mie/generer_bpm_sphere_unique.py 20 40 --rayon 0.75e-6 --indice 1.354
        --sortie report_mie/carte_validite/simulations_bpm --prefixe n1.354_d1.5_
    python report_mie/generer_bpm_sphere_unique.py 20 --pas 0.125e-6 --z-size 400
        (pas plus fin ; la profondeur du volume doit rester superieure a zc + rayon)

Author: Simon BECKER
License: GNU General Public License v3.0
"""

import argparse
import json
import os
import shutil
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
SIMU = os.path.join(os.path.dirname(os.path.dirname(ICI)), "Simu-Bacteria-Holograms")
DOSSIER_GUI = os.path.join(SIMU, "simu holo sphere with GUI")
SORTIE = os.path.join(ICI, "simulations_bpm")

# la sphere des experiences de diffusion: polystyrene de 1,9 um dans l'eau, a 660 nm
PARAMETRES = {
    "number_of_holograms": 1, "number_of_spheres": 1,
    "holo_size_xy": 1024, "border": 512, "upscale_factor": 2, "z_size": 200,
    "index_milieu": 1.33, "index_sphere": 1.58, "rayon_min": 0.95e-6, "rayon_max": 0.95e-6,
    "pix_size": 7e-6, "grossissement": 40, "distance_volume_camera": 0.0, "step_z": 0.5e-6,
    "wavelength": 660e-9, "illumination_mean": 1.0,
    "sensor_noise_std_min": 0.0, "sensor_noise_std_max": 0.0,
    "save_hologram_bmp": False, "save_hologram_tiff": False, "save_hologram_npy": True,
    "save_propagated_tiff": False, "save_propagated_npy": False,
    "save_segmentation_tiff": False, "save_segmentation_npy": False,
    "save_positions_csv": True, "save_holo_ref": False, "holo_ref_nb_planes": 1,
}


def main(distances_um, sortie=SORTIE, prefixe=""):
    sys.path.insert(0, DOSSIER_GUI)
    import processor_simu_sphere as proc            # ajoute aussi Simu-Bacteria-Holograms au chemin
    from libs import simu_hologram

    os.makedirs(sortie, exist_ok=True)
    dx = PARAMETRES["pix_size"] / PARAMETRES["grossissement"]
    centre = PARAMETRES["holo_size_xy"] // 2 * dx
    for zc_um in distances_um:
        zc = zc_um * 1e-6

        # une seule sphere, placee, au lieu du tirage aleatoire
        def une_sphere(**kwargs):
            return [simu_hologram.Sphere(centre, centre, zc, radius=PARAMETRES["rayon_min"])]
        simu_hologram.gen_random_sphere = une_sphere

        temporaire = os.path.join(sortie, "tmp_" + prefixe)
        dossiers = proc.create_output_directories(temporaire, save_holo_ref=False)
        proc.generate_hologram(dict(PARAMETRES), 0, dossiers)
        source = os.path.join(dossiers["simulated_hologram"], "holo_0.npy")
        shutil.copy(source, os.path.join(sortie, "{}bpm_z{:g}.npy".format(prefixe, zc_um)))
        shutil.rmtree(temporaire)
        print("BPM {}zc = {:g} um fait".format(prefixe, zc_um), flush=True)

    json.dump(dict(PARAMETRES, x0=centre, y0=centre, distances_um=list(distances_um)),
              open(os.path.join(sortie, prefixe + "parametres.json"), "w"), indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("distances", nargs="*", type=float, default=[10, 20, 40, 60, 80],
                        help="distances sphere - hologramme, en um")
    parser.add_argument("--rayon", type=float, default=None, help="rayon de la sphere (m)")
    parser.add_argument("--indice", type=float, default=None, help="indice de la sphere")
    parser.add_argument("--sortie", default=SORTIE)
    parser.add_argument("--prefixe", default="")
    parser.add_argument("--pas", type=float, default=None, help="pas de propagation step_z (m)")
    parser.add_argument("--upscale", type=int, nargs=2, default=None, metavar=("XY", "Z"),
                        help="sur-echantillonnage du masque en XY et en Z (jeux de donnees: 4 4)")
    parser.add_argument("--z-size", type=int, default=None,
                        help="nombre de tranches (profondeur du volume = z_size * pas)")
    a = parser.parse_args()
    if a.rayon is not None:
        PARAMETRES["rayon_min"] = PARAMETRES["rayon_max"] = a.rayon
    if a.indice is not None:
        PARAMETRES["index_sphere"] = a.indice
    if a.pas is not None:
        PARAMETRES["step_z"] = a.pas
    if a.z_size is not None:
        PARAMETRES["z_size"] = a.z_size
    if a.upscale is not None:
        PARAMETRES["upscale_factor"], PARAMETRES["upscale_factor_z"] = a.upscale
    main(a.distances, a.sortie, a.prefixe)
