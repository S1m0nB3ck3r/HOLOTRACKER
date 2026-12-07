# Simu-Bacteria-Holograms : passer à un masque fractionnaire en z

Rapport du 2026-12-05. Les mesures sont dans le dossier `report_mie/` de HOLOTRACKER (`RAPPORT.md`,
section « Convergence avec le pas de propagation »).

## En bref

Le simulateur écrit chaque objet dans un masque **binaire selon z** : une tranche du volume est
dans l'objet ou non, selon la position du centre de la tranche. Avec le pas actuel de 0,5 µm,
l'épaisseur optique d'un objet de moins d'un micromètre dépend alors de sa position par rapport à
la grille. Pour une bactérie couchée, elle varie de **0,56 à 1,43 fois la vraie**.

C'est la première source d'erreur du simulateur, devant les approximations de la BPM elle-même.

**À faire :** écrire dans chaque voxel la **fraction du voxel occupée par l'objet**, au lieu de 0 ou
1. Cette fraction est calculée directement dans le noyau d'insertion, sur
`upscale_factor_XY² × upscale_factor_z` sous-points. On garde le pas de 0,5 µm et le temps de calcul.
La mémoire baisse même : le volume sur-échantillonné en XY, aujourd'hui stocké en entier, n'existe
plus. Le reste du simulateur sait déjà traiter un masque fractionnaire : `phase_shift_through_plane`
applique un déphasage proportionnel à la valeur du masque.

## 1. Le problème

### Ce que fait le code

Pour une bactérie, `libs/simu_hologram.py`, `insert_bact_kernel` :

```python
pos_z = (i_z_min + z) * vox_size_z          # un seul point par tranche
...
if distance_squared < threshold * threshold:
    mask_volume[i_y_min + y, i_x_min + x, i_z_min + z] = 1.0
```

Pour une sphère, `insert_sphere_in_mask_volume` suit la même logique : la tranche est dedans si
son centre est à moins d'un rayon de l'objet.

Le déphasage d'une tranche vaut ensuite `shift_in_obj × masque`, avec
`shift_in_obj = 2π · step_z · (n_objet − n_milieu) / λ`. Le chemin optique à travers l'objet est
donc `step_z × (nombre de tranches à 1)`, un multiple de 0,5 µm.

### Un exemple

Prenons une sphère de 0,8 µm de diamètre, au pas de 0,5 µm :

| position du centre | tranches dans la sphère | épaisseur optique | erreur |
|---|---:|---:|---:|
| sur un plan de la grille | 1 (\|dz\| = 0,5 µm > r = 0,4 µm pour les voisines) | 0,5 µm | −38 % |
| décalé de 0,2 µm | 2 (dz = ±0,2 et 0,3 µm) | 1,0 µm | +25 % |

En latéral, ce problème n'existe pas : le masque est calculé sur une grille sur-échantillonnée
(`upscale_factor`), puis moyenné par blocs. Il est donc déjà fractionnaire en XY, mais pas en z.

### Ce que ça donne sur les bactéries simulées

Tirage Monte-Carlo pour une bactérie couchée de 0,7 à 0,9 µm d'épaisseur, placée au hasard par
rapport à la grille :

| pas | épaisseur optique / vraie | écart-type | décalage du centre du masque en z (σ) |
|---:|---:|---:|---:|
| **0,5 µm (actuel)** | **0,56 à 1,43** | **30 %** | 0,08 µm |
| 0,25 µm | 0,67 à 1,33 | 12 % | 0,05 µm |
| 0,125 µm | 0,83 à 1,17 | 6 % | 0,03 µm |

Les bactéries debout, avec leurs 1,4 à 1,6 µm selon z, sont moins touchées en proportion.

## 2. Ce qui le montre : comparaison avec Lorenz-Mie

Le test porte sur une sphère unique, simulée par le simulateur lui-même et comparée à la solution
exacte de Mie (`report_mie/convergence_pas_z.py`). On fait varier le pas et la position de la
sphère, sur un plan ou décalée de 0,2 µm.

| objet | pas | contraste BPM / Mie (sur plan / hors plan) | corrélation des franges |
|---|---:|---:|---:|
| n = 1,354, d = 0,8 µm (régime bactérien) | 0,5 µm | **0,96 / 1,20** | 0,986 / 0,988 |
| | 0,125 µm | 1,07 / 1,03 | 0,996 / 0,996 |
| n = 1,354, d = 1,5 µm | 0,5 µm | 1,04 / 0,93 | 0,994 / 0,984 |
| | 0,125 µm | 0,98 / 1,00 | 0,999 / 0,999 |
| bille de polystyrène (1,58 ; 1,9 µm) | 0,5 µm | 1,07 / 0,92 | 0,961 / 0,970 |
| | 0,125 µm | 1,01 / 1,02 | 0,992 / 0,993 |

- **Le même objet, déplacé de 0,2 µm, change de contraste de 25 %** au pas de 0,5 µm. Seul le masque
  binaire peut produire cela.
- **Quand le pas diminue, la BPM converge vers Mie**, y compris pour la bille de polystyrène. L'erreur
  intrinsèque de la BPM, qui est scalaire, ne propage que vers l'avant et traite chaque tranche comme
  un écran mince, est donc petite. C'est la discrétisation qui domine.

## 3. Pourquoi c'est important pour la publication

1. **Le benchmark de HOLOTRACKER est fait sur ces hologrammes.** Le contraste des bactéries couchées
   fluctue de ±30 % pour une raison purement numérique. Or ce sont elles que le pipeline perd en
   premier : 92 % de rappel contre 97 % pour les debout, à N = 500. Une partie de cet écart pourrait
   venir du simulateur, et un relecteur qui connaît la BPM peut poser la question.
2. **La vérité terrain en z est légèrement faussée.** Le centre optique de l'objet s'écarte de sa
   position déclarée de 0,08 µm (σ). C'est peu devant le σZ mesuré de 0,26 µm, mais c'est un biais
   du simulateur, pas de la méthode.
3. **La validation contre Lorenz-Mie serait plus propre.** On pourrait écrire que la BPM reproduit
   Mie à 2–3 % près en contraste, au lieu de « à 4 % près si l'objet tombe sur un plan ».

## 4. Pourquoi un masque fractionnaire plutôt qu'un pas plus fin

| | pas de 0,25 µm, méthode actuelle | masque fractionnaire au pas de 0,5 µm |
|---|---|---|
| fluctuation de l'épaisseur optique | ±12 % (reste) | quasi nulle (≈ 1/(2·upscale_factor_z) de tranche) |
| temps de propagation | ×2 | inchangé |
| mémoire GPU (100 µm de profondeur, 1024², upscale_factor_XY = 2) | ~5,9 Go : trop juste pour la Quadro RTX 3000 (6 Go) | ~1,3 Go (voir section 5) |
| code à modifier | aucun | les deux fonctions d'insertion |

Il reste une approximation dans les deux cas : le déphasage d'une tranche est appliqué en un seul
plan. Cela place la phase à ±step_z/2 près de son emplacement réel. D'après le test de convergence,
l'effet est faible : les résultats aux pas de 0,25 et 0,125 µm sont très proches.

On peut aussi combiner les deux, avec un masque fractionnaire et un pas plus fin. Le nouveau calcul
du masque rend ce pas de 0,25 µm possible en mémoire (~2,5 Go), au prix d'un temps doublé. Mais à
0,5 µm, le masque fractionnaire suffit probablement.

## 5. Comment le faire

### Deux paramètres explicites

Le paramètre `upscale_factor` actuel devient `upscale_factor_XY`. On ajoute `upscale_factor_z`.
Chaque voxel final est représenté par `upscale_factor_XY × upscale_factor_XY × upscale_factor_z`
sous-points, et le masque y vaut la fraction des sous-points qui tombent dans l'objet.

### La moyenne se fait dans le noyau, pas sur un volume stocké

Aujourd'hui, le sur-échantillonnage latéral se fait en deux temps :
1. le masque est écrit dans un volume `(1024·2) × (1024·2) × 200` en `float16`, soit 1,7 Go ;
2. ce volume est moyenné par blocs `reshape(...).mean(axis=(1, 3))`.

Étendre ce schéma à z doublerait le volume intermédiaire, à 3,4 Go pour `upscale_factor_z = 2`.
À la place, **le noyau d'insertion teste lui-même les sous-points de chaque voxel final** et écrit
directement la fraction dans le volume `1024 × 1024 × 200`. Le volume sur-échantillonné disparaît :

| méthode | mémoire du masque (1024² × 200 plans) |
|---|---:|
| actuelle : volume 2048² stocké puis moyenné (XY seul) | 1,7 Go + 0,4 Go |
| la même, étendue à z (`upscale_factor_z = 2`) | 3,4 Go + 0,4 Go |
| **sous-points testés dans le noyau (XY et z, tout facteur)** | **0,4 Go** |

Le coût de calcul est négligeable : `upscale_factor_XY² × upscale_factor_z` tests de distance par
voxel, soit 32 pour 2 × 2 × 8, et seulement dans la boîte englobante de chaque objet.

**`upscale_grid_shift` n'est plus nécessaire.** Les sous-points sont placés symétriquement autour
du point d'échantillonnage du voxel, à `((s + 0,5) / up − 0,5) · vox`, et il n'y a plus de bloc
décentré à corriger. Ce sont d'ailleurs exactement les points de la grille fine actuelle une fois
décalée : `i·vox + (k − (up − 1)/2)·vox/up`. D'où le test de non-régression de la section 6.

### `insert_bact_kernel`

Le noyau parcourt désormais la grille finale. Esquisse :

```python
# sous-points du voxel (x, y, z) de la grille finale, places symetriquement autour du point
# d'echantillonnage (i * vox_size)
compte = 0
for sx in range(upscale_factor_XY):
    for sy in range(upscale_factor_XY):
        for sz in range(upscale_factor_z):
            pos_x = (i_x_min + x) * vox_size_xy + ((sx + 0.5) / upscale_factor_XY - 0.5) * vox_size_xy
            pos_y = (i_y_min + y) * vox_size_xy + ((sy + 0.5) / upscale_factor_XY - 0.5) * vox_size_xy
            pos_z = (i_z_min + z) * vox_size_z + ((sz + 0.5) / upscale_factor_z - 0.5) * vox_size_z
            ... (meme calcul de distance au segment qu'aujourd'hui)
            if distance_squared < threshold * threshold:
                compte += 1
fraction = compte / (upscale_factor_XY * upscale_factor_XY * upscale_factor_z)
if fraction > mask_volume[i_y_min + y, i_x_min + x, i_z_min + z]:
    mask_volume[i_y_min + y, i_x_min + x, i_z_min + z] = fraction
```

Ici, `vox_size_xy` est la taille du voxel **final**, 0,175 µm, et non plus la taille divisée par le
facteur d'upscale.

### `insert_sphere_in_mask_volume`

Même principe en NumPy/CuPy vectorisé : trois axes de sous-points supplémentaires sur `dx`, `dy`
et `dz`, puis une moyenne sur ces axes avant le `xp.maximum(...)` qui existe déjà. Les tableaux
intermédiaires ne couvrent que la boîte englobante de la sphère : leur taille reste petite.

### Appelants

`processor_simu_bact.py`, `processor_simu_sphere.py`, `main_simu_hologram.py`,
`main_simu_hologram_triple_illumination.py`, `Hybrid_REAL_SIMU_HOLOGRAMS/real_simulation.py` et
`stats scripts/report_common.py`. Pour chacun :
- supprimer l'allocation de `cp_mask_volume_upscaled` et la moyenne `reshape(...).mean(...)` ;
- insérer directement dans `cp_mask_volume` (1024 × 1024 × z_size) ;
- passer `upscale_factor_XY` et `upscale_factor_z` aux fonctions d'insertion ;
- garder `cp.flip(..., axis=2)`, qui s'applique désormais à `cp_mask_volume`.

### Points d'attention

- **Boîte englobante.** Il faut l'élargir d'un demi-voxel de chaque côté, en XY comme en z. Un voxel
  dont le centre est hors de l'objet peut maintenant en contenir une partie.
- **Objets qui se chevauchent.** Aujourd'hui, le noyau des bactéries écrit `= 1.0`. Avec des
  fractions, on garde le maximum de la valeur existante et de la nouvelle, comme le fait déjà
  l'insertion des sphères. C'est une approximation quand deux objets partagent un voxel : le
  maximum se prend désormais sur le voxel final, et non plus sur chaque sous-voxel. Ce cas est rare
  et sans conséquence aux densités simulées.
- **Choix de `upscale_factor_z`.** Avec 8, l'épaisseur optique est juste à 1/16 de tranche près,
  soit environ 0,03 µm au pas de 0,5 µm. C'est la valeur recommandée, puisqu'elle ne coûte plus de
  mémoire. Avec 2, la fraction ne prend que les valeurs 0, ½ et 1, et la précision ne vaut guère
  mieux qu'un pas de 0,25 µm.
- **Le type `float16` du masque** suffit : les fractions k/32 sont représentables exactement.
- **`cp_intensity_volume`** (0,84 Go pour 200 plans) est alloué même quand les plans propagés ne sont
  pas enregistrés. Ne l'allouer que si `save_propagated_*` est demandé ramène la mémoire totale
  sous 1 Go.

## 6. Comment vérifier

1. **Non-régression.** Avec `upscale_factor_XY = 2` et `upscale_factor_z = 1`, le masque doit être
   identique à celui d'aujourd'hui, et donc les hologrammes aussi. La seule exception est le cas,
   rare, de deux objets dans un même voxel. Les deux calculs testent les mêmes points, et les
   fractions k/4 sont exactes en `float16`.
2. **Relancer `report_mie/convergence_pas_z.py` avec `upscale_factor_z = 8` au pas de 0,5 µm.**
   - Le contraste de la sphère de 0,8 µm ne doit plus dépendre de sa position : sur plan et hors plan
     doivent coïncider.
   - Il doit s'approcher des valeurs obtenues au pas de 0,125 µm : 1,03 à 1,07.
3. **Vérifier qu'aucun décalage en z n'apparaît.** Le pic du critère de focus d'une sphère isolée ne
   doit pas se déplacer par rapport au masque binaire sur plan (moins de 0,02 µm).
4. **Mesurer la mémoire GPU** avant et après (`cp.get_default_memory_pool().used_bytes()`), pour
   confirmer le gain d'environ 1,7 Go.
5. **Régénérer les jeux `SIMULATED HOLO/BACTERIA/N10 … N500`** avec les mêmes graines, si possible.
   Relancer ensuite le benchmark de HOLOTRACKER (`report_benchmark/`) et comparer :
   - le rappel des couchées et des debout ;
   - σZ et le biais Z ;
   - F1 selon la densité.

   Si l'écart entre couchées et debout se réduit, c'était en partie un artefact du simulateur.
