# SIMU FILM STATISTIQUE FOND REEL

Les memes films que SIMU FILM STATISTIQUE (memes trajectoires, meme verite terrain, memes graines),
rendus de facon plus proche du film reel, d'apres les mesures de report_bruit_reel/RAPPORT.md :

| | SIMU FILM STATISTIQUE | SIMU FILM STATISTIQUE FOND REEL |
|---|---|---|
| Pupille de l'objectif | aucune | NA 0,9 : le champ au capteur est coupe au-dela de 244 pixels de Fourier, avant le module au carre |
| Fond | uniforme, gris 120 | fond reel de Film REF 2 : REEL/FONDS_STRUCTURES/bacteria2_1, un fond par image |
| Bruit blanc | 0,015 du fond | 0,011 du fond (celui du film reel) |

Composition : BMP = I_simulee x fond(t) + bruit, I_simulee de fond 1. Les 100 fonds de la serie sont
parcourus en aller-retour si le film est plus long.

| Film | Bacteries par image (mediane) | Trajectoires (dont nageuses) |
|---|---|---|
| SIMU_STAT_N050 | 52 | 59 (14) |
| SIMU_STAT_N100 | 95 | 101 (17) |
| SIMU_STAT_N200 | 199 | 211 (32) |

**A savoir avant de s'en servir :**
- Distance volume-camera 30 um, comme SIMU FILM STATISTIQUE : reconstruire a partir de 30 um
  (`--z-start 30` dans holotracker_cli.py).
- **Le fond fixe ne s'enleve qu'en divisant par l'hologramme moyen du FILM**, comme Locate. Diviser chaque
  image par sa propre moyenne (ce que fait report_benchmark/benchmark.py pour les jeux a fond uniforme) laisse
  le motif des poussieres, 13,5 % d'ecart-type.
- **Le fond contient des bacteries reelles immobiles ou presque**, sans verite terrain. Apres division par
  l'hologramme moyen, elles laissent un residu de 0,8 a 1 %. Pour un score de detection, reperer ces objets
  (Locate sur les fonds seuls) et ne pas compter leurs detections comme fausses.

Chaque dossier : holo_000.bmp ... holo_099.bmp ; verite_terrain.csv (identique a celle de SIMU FILM
STATISTIQUE) ; parametres.json (avec fond_reel, bruit_capteur, ouverture_numerique, pupille_px) ;
trajectoires.png.

Genere par Simu-Bacteria-Holograms/SIMU_FILM_REF/generate_film_statistique.py (2026-12-16) :

    python SIMU_FILM_REF/generate_film_statistique.py --realiste
