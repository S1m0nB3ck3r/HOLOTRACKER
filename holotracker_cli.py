# -*- coding: utf-8 -*-

"""
Filename: holotracker_cli.py

Description:
HoloTracker en ligne de commande: localisation (Locate) puis suivi (Link), sans interface.

    python holotracker_cli.py --dataset "HOLOGRAM_DATA/REEL/bacteria 1" --output-dir results
    python holotracker_cli.py --mode locate --dataset <dossier> --nz 200 --dz 0.5
    python holotracker_cli.py --threshold adaptive --dataset <dossier>   (MAD adaptatif)
    python holotracker_cli.py --mode link --input results/locate.csv --search-range 5 --memory 3
    python holotracker_cli.py --help

Interface de Michel GROSS (decembre 2026), reprise telle quelle: memes options, memes unites
(micrometres et nanometres sur la ligne de commande, convertis en metres pour le calcul),
memes verifications, memes messages. Sorties dans --output-dir:
    locate.csv   le CSV de Locate, a l'identique de celui du GUI;
    tracks.csv   le CSV de Link: 'OBJECT NUMBER' y est remplace par 'TRAJECTORY NUMBER',
                 -1 pour une detection laissee hors de toute trajectoire.
Un fichier n'est remplace qu'une fois son calcul termine.

Ce fichier ne calcule rien.

- La localisation EST l'un des deux scripts de code_locate/, choisi par --threshold, et le
  script n'est pas modifie:
    fixed     script_localisation_pipeline_local_MAD_CCL.py, la combinaison que retient le GUI
              (defaut);
    adaptive  script_localisation_pipeline_local_MAD_ADAPTATIF_CCL.py, le meme pipeline suivi
              du decoupage adaptatif des composantes (methode de Michel Gross).
  Les deux ont les memes parametres et les memes lignes reperees. Le CLI:
    1. execute le debut du script (imports et parametres, aucun calcul) pour en lire les
       valeurs par defaut;
    2. y applique les options de la ligne de commande et verifie le resultat;
    3. insere, juste avant les allocations GPU du script, les lignes qui reaffectent les
       parametres modifies, les affiche, et execute le script complet.
  Le script reste ainsi la seule reference des valeurs par defaut, et se lit seul.
  report_bacteria_dynamics/localiser_film.py procede de la meme facon.
- Le suivi appelle code_link/processor.py: les memes fonctions que l'interface de Link.

Hologramme moyen: cache dans <dataset>/mean/mean_holo.npy, comme le script; pour une autre
taille ou un autre type d'image, mean_holo_<X>x<Y>_<type>.npy. --recompute-mean efface le
cache avant le calcul, a utiliser si les images du dossier ont change.

Author: Michel GROSS (interface), Simon BECKER
Date: 2026-12-15

License:
GNU General Public License v3.0

Copyright (C) [2026] Simon BECKER

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program. If not, see <https://www.gnu.org/licenses/>.
"""

import argparse
import math
import os
import sys

RACINE = os.path.dirname(os.path.abspath(__file__))
DOSSIER_CODE_LOCATE = os.path.join(RACINE, 'code_locate')
# --threshold choisit le script de localisation. Le nom de l'option et ses deux valeurs sont
# ceux du code de Michel Gross (holotracker_py, --threshold adaptive|fixed).
SCRIPTS_LOCATE = {
    'fixed': os.path.join(DOSSIER_CODE_LOCATE, 'script_localisation_pipeline_local_MAD_CCL.py'),
    'adaptive': os.path.join(DOSSIER_CODE_LOCATE, 'script_localisation_pipeline_local_MAD_ADAPTATIF_CCL.py'),
}

# Les deux lignes du script que le CLI repere, identiques dans les deux scripts. Si l'une d'elles change dans le script, le CLI
# s'arrete avec un message plutot que de calculer avec de mauvais parametres.
LIGNE_ALLOCATIONS = '# --------------------------------------------------------------- allocations GPU\n'
LIGNE_CACHE = "chemin_cache = os.path.join(path, 'mean', 'mean_holo.npy')\n"

# Le script ne garde que leur rapport (medium_wavelenght = 660e-9 / 1.33). Il faut les deux
# termes quand une seule des deux options est donnee, et pour convertir --na.
LONGUEUR_ONDE_SCRIPT = 660e-9
INDICE_SCRIPT = 1.33

# Les noms de focus.Focus_type, sans ALL. Recopies ici plutot qu'importes: importer focus
# charge CuPy, et le mode link doit tourner sans carte graphique.
FOCUS = ('SUM_OF_VARIANCE', 'TENEGRAD', 'SUM_OF_GRADIENT',
         'SUM_OF_LAPLACIAN', 'SUM_OF_INTENSITY', 'MEAN_ARITH_ALL', 'MEAN_GEO_ALL')

# Les variables du script que les options peuvent changer.
VARIABLES = ('path', 'type_image', 'cam_nb_pix_X', 'cam_nb_pix_Y', 'nb_plane',
             'cam_magnification', 'cam_pix_size', 'dx', 'dy', 'medium_wavelenght',
             'dz', 'distance_ini', 'filtre_passe_haut', 'filtre_passe_bas', 'type_focus',
             'sum_size', 'nb_StdVar_threshold', 'maille_xy', 'maille_z', 'pas_xy', 'pas_z',
             'n_connectivity', 'min_voxel', 'max_voxel')


# ============================================================ arguments

def make_parser():
    p = argparse.ArgumentParser(description='Command-line interface for the original HoloTracker '
                                            'Locate and Link pipeline.',
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--mode', choices=('all', 'locate', 'link'), default='all',
                   help='Run localization and linking, localization only, or linking only')
    p.add_argument('--output-dir', default='results',
                   help='Directory for locate.csv and/or tracks.csv')
    p.add_argument('--input', help='Existing localization CSV, link mode only; defaults to output-dir/locate.csv')
    link = p.add_argument_group('Trajectory linking (original TrackPy processor)')
    link.add_argument('--search-range', type=float, nargs='+', default=[5.0], metavar='UM',
                      help='One radius or three X Y Z radii in micrometres')
    link.add_argument('--memory', type=int, default=3, help='Maximum number of missing frames')
    link.add_argument('--min-length', type=int, default=0, help='Minimum trajectory length in detections; 0 disables filtering')

    loc = p.add_argument_group('Localization (omitted options keep the original script defaults)')
    loc.add_argument('--dataset', help='Hologram directory (default: HOLOGRAM_DATA/REEL/bacteria 1 in repository)')
    loc.add_argument('--image-type', help='Image extension (default: bmp)')
    loc.add_argument('--threshold', choices=tuple(SCRIPTS_LOCATE),
                     help='fixed: local MAD threshold, as the GUI (script_localisation_pipeline_local_MAD_CCL.py); '
                          'adaptive: the same, then components holding several objects are split by '
                          'raising their own threshold (script_localisation_pipeline_local_MAD_ADAPTATIF_CCL.py) '
                          '(default: fixed)')
    loc.add_argument('--focus', type=str.upper, choices=FOCUS, help='Focus criterion (default: SUM_OF_VARIANCE)')
    for opt, kind, description in (
        ('nx', int, 'Image width in pixels (default: 1024)'),
        ('ny', int, 'Image height in pixels (default: 1024)'),
        ('nz', int, 'Number of axial planes (default: 240)'),
        ('dz', float, 'Axial step in micrometres (default: 0.5)'),
        ('z-start', float, 'First reconstruction distance in micrometres (default: 0)'),
        ('wavelength', float, 'Vacuum wavelength in nm (default: 660)'),
        ('n-medium', float, 'Medium refractive index (default: 1.33)'),
        ('magnification', float, 'Magnification (default: 40)'),
        ('high-pass', float, 'Inner Fourier radius in pixels (default: 15)'),
        ('window', int, 'Focus window width in pixels (default: 9)'),
        ('mad', float, 'Local MAD coefficient K (default: 25)'),
        ('maille-xy', int, 'MAD cell width in pixels (default: 64)'),
        ('maille-z', int, 'MAD cell depth in planes (default: 25)'),
        ('pas-xy', int, 'MAD XY sampling stride (default: 4)'),
        ('pas-z', int, 'MAD Z sampling stride (default: 5)'),
        ('min-voxel', int, 'Minimum component size (default: 0, disabled)'),
        ('max-voxel', int, 'Maximum component size (default: 0, disabled)'),
    ):
        loc.add_argument('--' + opt, type=kind, help=description)
    pix = loc.add_mutually_exclusive_group()
    pix.add_argument('--pixel-size', type=float, help='Camera pixel pitch in micrometres (default: 7)')
    pix.add_argument('--dx', type=float, help='Effective object-plane pixel pitch in micrometres')
    band = loc.add_mutually_exclusive_group()
    band.add_argument('--low-pass', type=float, help='Outer Fourier radius in pixels (default: 0, disabled)')
    band.add_argument('--na', type=float, help='Numerical aperture for the low-pass cutoff (square grid only)')
    loc.add_argument('--connectivity', type=int, choices=(6, 18, 26), help='CCL connectivity (default: 26)')
    loc.add_argument('--recompute-mean', action='store_true', help='Recompute the temporal background (default: reuse cache)')
    return p


LOCATE_OPTIONS = ('dataset', 'image-type', 'threshold', 'focus', 'nx', 'ny', 'nz', 'dz',
                  'z-start', 'wavelength', 'n-medium', 'magnification', 'pixel-size',
                  'dx', 'high-pass', 'low-pass', 'na', 'window', 'mad', 'maille-xy',
                  'maille-z', 'pas-xy', 'pas-z', 'connectivity', 'min-voxel', 'max-voxel')


def localization_options_given(args):
    """Les options de localisation presentes sur la ligne de commande."""
    given = [opt for opt in LOCATE_OPTIONS if getattr(args, opt.replace('-', '_')) is not None]
    if args.recompute_mean:
        given.append('recompute-mean')
    return given


# ============================================================ 1. Locate

def lire_script(chemin_script):
    with open(chemin_script, encoding='utf-8') as f:
        texte = f.read()
    for ligne in (LIGNE_ALLOCATIONS, LIGNE_CACHE):
        if texte.count(ligne) != 1:
            raise RuntimeError('ligne introuvable dans {}: {!r}'.format(chemin_script, ligne))
    return texte


def parametres_du_script(texte, chemin_script):
    """Execute le debut du script, jusqu'aux allocations GPU: imports et parametres, aucun
    calcul. Rend ses variables, donc ses valeurs par defaut."""
    debut = texte.split(LIGNE_ALLOCATIONS)[0]
    variables = {'__name__': '__main__', '__file__': chemin_script}
    exec(compile(debut, chemin_script, 'exec'), variables)
    return variables


def appliquer_options(parser, args, script):
    """Les parametres du script apres application des options, verifies.

    Memes conversions et memes verifications que la version de Michel Gross, qui les
    faisait dans le script. Rend {variable du script: valeur}.
    """
    r = {nom: script[nom] for nom in VARIABLES}

    # Ou lire: dossier et type d'image
    if args.dataset is not None:
        r['path'] = os.path.abspath(args.dataset)
    if args.image_type is not None:
        r['type_image'] = args.image_type.lstrip('.').lower()

    # Volume
    if args.nx is not None:
        r['cam_nb_pix_X'] = args.nx
    if args.ny is not None:
        r['cam_nb_pix_Y'] = args.ny
    if args.nz is not None:
        r['nb_plane'] = args.nz
    if args.dz is not None:
        r['dz'] = args.dz * 1e-6
    if args.z_start is not None:
        r['distance_ini'] = args.z_start * 1e-6

    # Optique: pixel, grandissement, longueur d'onde
    if args.magnification is not None:
        r['cam_magnification'] = args.magnification
    if args.pixel_size is not None:
        r['cam_pix_size'] = args.pixel_size * 1e-6
    elif args.dx is not None:
        # --dx est le pas dans le plan objet: on remonte au pixel de la camera
        r['cam_pix_size'] = args.dx * 1e-6 * r['cam_magnification']
    longueur_onde = LONGUEUR_ONDE_SCRIPT if args.wavelength is None else args.wavelength * 1e-9
    indice = INDICE_SCRIPT if args.n_medium is None else args.n_medium
    if args.wavelength is not None or args.n_medium is not None:
        if not (math.isfinite(longueur_onde) and longueur_onde > 0 and math.isfinite(indice) and indice > 0):
            parser.error('Wavelength and refractive index must be finite and positive')
        r['medium_wavelenght'] = longueur_onde / indice
    if not (math.isfinite(r['cam_magnification']) and r['cam_magnification'] > 0
            and math.isfinite(r['cam_pix_size']) and r['cam_pix_size'] > 0):
        parser.error('Magnification and pixel pitch must be finite and positive')
    r['dx'] = r['dy'] = r['cam_pix_size'] / r['cam_magnification']

    # Filtre spectral
    if args.high_pass is not None:
        r['filtre_passe_haut'] = args.high_pass
    if args.low_pass is not None:
        r['filtre_passe_bas'] = args.low_pass
    elif args.na is not None:
        if r['cam_nb_pix_X'] != r['cam_nb_pix_Y']:
            parser.error('--na requires a square reconstruction grid; use --low-pass for a pixel radius')
        if not (math.isfinite(args.na) and 0 < args.na <= indice):
            parser.error('--na must be positive and no greater than the medium refractive index')
        # frequence de coupure NA / lambda, exprimee en pixels de la transformee
        r['filtre_passe_bas'] = r['cam_nb_pix_X'] * r['dx'] * args.na / longueur_onde

    # Focus, seuil, composantes connexes
    if args.focus is not None:
        r['type_focus'] = script['Focus_type'][args.focus]
    if args.window is not None:
        r['sum_size'] = args.window
    if args.mad is not None:
        r['nb_StdVar_threshold'] = args.mad
    for option, variable in (('maille_xy', 'maille_xy'), ('maille_z', 'maille_z'),
                             ('pas_xy', 'pas_xy'), ('pas_z', 'pas_z'),
                             ('connectivity', 'n_connectivity'),
                             ('min_voxel', 'min_voxel'), ('max_voxel', 'max_voxel')):
        if getattr(args, option) is not None:
            r[variable] = getattr(args, option)

    # Verifications sur les valeurs finales, options et valeurs par defaut confondues
    if min(r['cam_nb_pix_X'], r['cam_nb_pix_Y'], r['nb_plane'], r['sum_size'],
           r['maille_xy'], r['maille_z'], r['pas_xy'], r['pas_z']) <= 0:
        parser.error('Dimensions, window, cell sizes and strides must be positive')
    if min(r['cam_nb_pix_X'], r['cam_nb_pix_Y']) < r['maille_xy'] or r['nb_plane'] < r['maille_z']:
        parser.error('The reconstruction volume must contain at least one complete MAD cell')
    if r['maille_xy'] % r['pas_xy'] or r['maille_z'] % r['pas_z']:
        parser.error('MAD sampling strides must divide the corresponding cell sizes')
    if not all(math.isfinite(r[v]) for v in ('dz', 'distance_ini', 'filtre_passe_haut',
                                             'filtre_passe_bas', 'nb_StdVar_threshold')):
        parser.error('Numeric parameters must be finite')
    if r['dz'] <= 0 or r['nb_StdVar_threshold'] < 0 or min(r['filtre_passe_haut'], r['filtre_passe_bas']) < 0:
        parser.error('Positive dz and non-negative MAD/filter radii are required')
    if r['filtre_passe_bas'] != 0 and r['filtre_passe_bas'] <= r['filtre_passe_haut']:
        parser.error('The outer Fourier radius must exceed the inner radius')
    if min(r['min_voxel'], r['max_voxel']) < 0 or (r['max_voxel'] and r['max_voxel'] < r['min_voxel']):
        parser.error('Invalid voxel limits')
    if not os.path.isdir(r['path']):
        parser.error('Dataset directory does not exist: ' + r['path'])
    if not any(os.path.isfile(os.path.join(r['path'], f)) and f.split('.')[-1].lower() == r['type_image']
               for f in os.listdir(r['path'])):
        parser.error('No .' + r['type_image'] + ' images in ' + r['path'])
    return r


def chemin_hologramme_moyen(r):
    """Le cache du script, ou un cache distinct si la taille ou le type d'image changent."""
    if (r['cam_nb_pix_X'], r['cam_nb_pix_Y'], r['type_image']) == (1024, 1024, 'bmp'):
        return os.path.join(r['path'], 'mean', 'mean_holo.npy')
    return os.path.join(r['path'], 'mean', 'mean_holo_{}x{}_{}.npy'.format(
        r['cam_nb_pix_X'], r['cam_nb_pix_Y'], r['type_image']))


def run_locate(parser, args, output):
    chemin_script = SCRIPTS_LOCATE[args.threshold or 'fixed']
    texte = lire_script(chemin_script)
    sys.path.insert(0, DOSSIER_CODE_LOCATE)
    script = parametres_du_script(texte, chemin_script)
    r = appliquer_options(parser, args, script)

    # Seules les valeurs modifiees sont reaffectees: le bloc affiche dit exactement ce qui
    # differe du script.
    lignes = ['# --------------------------------------------------------------- holotracker_cli.py']
    for nom in VARIABLES:
        if r[nom] != script[nom]:
            valeur = 'Focus_type.' + r[nom].name if nom == 'type_focus' else repr(r[nom])
            lignes.append('{} = {}'.format(nom, valeur))
    # Le script ecrit son CSV image par image: il travaille sous un nom provisoire, renomme
    # a la fin. Un lancement interrompu ne laisse donc pas un locate.csv incomplet.
    en_cours = output + '.en_cours'
    lignes.append('result_filename = {!r}'.format(en_cours))
    bloc = '\n'.join(lignes) + '\n\n'
    print('Locate: ' + chemin_script + '\n' + bloc, flush=True)

    chemin_cache = chemin_hologramme_moyen(r)
    if args.recompute_mean and os.path.exists(chemin_cache):
        os.remove(chemin_cache)

    texte = texte.replace(LIGNE_ALLOCATIONS, bloc + LIGNE_ALLOCATIONS)
    texte = texte.replace(LIGNE_CACHE, 'chemin_cache = {!r}\n'.format(chemin_cache))
    exec(compile(texte, chemin_script, 'exec'), {'__name__': '__main__', '__file__': chemin_script})

    if not os.path.isfile(en_cours):
        raise RuntimeError('Localization produced no CSV')
    os.replace(en_cours, output)
    print('Localization saved: ' + output, flush=True)


# ============================================================ 2. Link

def run_link(source, output, radii, memory, minlength):
    import pandas as pd
    sys.path.insert(0, RACINE)
    from code_link import processor

    orig = pd.read_csv(source)
    required = {'HOLOGRAM NUMBER', 'OBJECT NUMBER', 'X POSITION (m)',
                'Y POSITION (m)', 'Z POSITION (m)', 'NUMBER OF VOXEL'}
    if not required.issubset(orig.columns):
        raise ValueError('Input must be an original HoloTracker Locate CSV; missing: '
                         + ', '.join(sorted(required - set(orig.columns))))
    detections = processor.load_localisation_csv(source)
    # Toujours un triplet (X, Y, Z) en metres, comme l'interface de Link.
    if len(detections):
        trajectories = processor.link_df(detections, radii, memory, minlength=minlength)
    else:
        trajectories = pd.DataFrame({'particle': pd.Series(dtype=int)})
    table, assigned = processor.build_trajectory_table(orig, trajectories)

    en_cours = output + '.en_cours'
    table.to_csv(en_cours, index=False)
    os.replace(en_cours, output)
    ntracks = int(trajectories['particle'].nunique())
    print(f'Link: {assigned}/{len(orig)} detections assigned, {ntracks} trajectories', flush=True)
    print('Trajectories saved: ' + output, flush=True)


# ============================================================ main

def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    if args.input is not None and args.mode != 'link':
        parser.error('--input is only used with --mode link')
    if args.mode == 'link' and localization_options_given(args):
        parser.error('Localization options are not used in --mode link')
    if len(args.search_range) not in (1, 3) or not all(math.isfinite(x) and x > 0 for x in args.search_range):
        parser.error('--search-range requires one or three positive finite radii')
    if args.memory < 0 or args.min_length < 0:
        parser.error('--memory and --min-length must be non-negative')
    # micrometres -> metres; un rayon unique vaut pour les trois axes
    radii = tuple(x * 1e-6 for x in (args.search_range * 3 if len(args.search_range) == 1 else args.search_range))

    directory = os.path.abspath(args.output_dir)
    loc = os.path.join(directory, 'locate.csv')
    tracks = os.path.join(directory, 'tracks.csv')
    source = os.path.abspath(args.input) if args.input is not None else loc
    if args.mode == 'link' and not os.path.isfile(source):
        parser.error('Localization CSV not found: ' + source)
    if args.mode in ('all', 'link') and source == tracks:
        parser.error('Input localization CSV must differ from tracks.csv')
    os.makedirs(directory, exist_ok=True)

    try:
        if args.mode in ('all', 'locate'):
            run_locate(parser, args, loc)
        if args.mode in ('all', 'link'):
            run_link(source, tracks, radii, args.memory, args.min_length)
    except (OSError, ValueError, RuntimeError) as error:
        print('HoloTracker error: ' + str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
