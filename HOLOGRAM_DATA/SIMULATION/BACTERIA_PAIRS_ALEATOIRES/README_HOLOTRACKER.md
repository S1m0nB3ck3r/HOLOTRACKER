# BACTERIA_PAIRS_ALEATOIRES — paires de bactéries quelconques

Généré le 2026-12-15 par `Simu-Bacteria-Holograms/SIMU_BACT_PAIRS/generate_random_bact_pairs.py`
(à lancer depuis la racine de Simu-Bacteria-Holograms, CUDA dans le PATH ; ~35 s).

**Question posée.** À partir de quelle distance deux bactéries prises au hasard sont-elles vues par
HOLOTRACKER Locate comme deux objets ? Les angles ne sont pas fixés : on mesure un taux de séparation
selon la seule distance, moyenné sur les orientations, comme dans un vrai échantillon. La dépendance à
l'angle de la paire est mesurée à part, sur les billes de `SPHERE_PAIRS_D08_n1.354/`.

Ce jeu remplace dans git `BACTERIA_PAIRS/` (grille de 4 classes d'orientation × 7 angles × 19 distances
× 10 répétitions, 5 Go), qui reste hors git et dont viennent les résultats de
`report_bacteria_pairs/resultats_K25/`.

## Contenu

- **10 distances** centre à centre : 2 · 3 · 4 · 5 · 6 · 7 · 8 · 10 · 14 · 20 µm, serrées entre 4 et
  8 µm, là où les paires se séparent ;
- **30 hologrammes par distance**, 300 en tout, en `.bmp` 8 bits seulement (~270 Mo dans git) ;
- une paire par hologramme, centrée sur l'image à Z = 50 µm du capteur.

Pour chaque hologramme, tirés indépendamment :

| tirage | loi |
|---|---|
| direction de l'axe de la paire | isotrope : azimut ψ uniforme, élévation α au-dessus du plan XY avec sin α uniforme (α = 0° latérale, 90° axiale) |
| orientation de chaque bâtonnet | isotrope (θ uniforme, cos φ uniforme) |
| centre de la paire | décalé d'une fraction de voxel : ±vox/2 en X et Y, ±step_z/2 en Z |
| bruit capteur | gaussien, écart-type 0,015 |

Avec un axe isotrope, la moitié des paires est à moins de 30° du plan XY, et 13 % sont à plus de 60°
(quasi axiales).

**Les bactéries ne se touchent jamais.** Elles font 1,5 µm de long : à partir de 2 µm entre centres,
l'écart entre leurs surfaces vaut au moins 0,5 µm (bout à bout dans l'axe) ; le minimum mesuré sur le jeu
est 0,55 µm. Une première version allait jusqu'à 1 µm. L'écart y était inférieur à 0,2 µm, et à un voxel
pour 28 paires sur 30 : les deux bactéries étaient au contact. Cette distance a été retirée le
2026-12-15. La graine de chaque hologramme dépend de sa distance, pas de la position de celle-ci dans
la liste (`seed` = 20261215 + 1000 × d en dixièmes de µm + n).

## Optique et objets

Ceux de `BACTERIA_PAIRS/` : 1024 × 1024 pixels de 7 µm, ×40 (voxel 0,175 µm), λ = 660 nm, volume de
200 plans de 0,5 µm, distance volume-caméra 0. Bâtonnets de 1,5 µm de long (bout à bout) et 0,8 µm
d'épaisseur, indice 1,354 dans un milieu d'indice 1,33. Simulation BPM multi-tranches.

## Fichiers

```
d_<d>um/simulated_hologram/holo_<n>.bmp     hologramme, étiré min-max sur 0-255
d_<d>um/object_positions/bact_<n>.csv       positions (m) et angles des deux bactéries (+ .txt)
d_<d>um/parameters_simu_bact.json           paramètres de simulation
index.csv                                   une ligne par hologramme
```

Colonnes de `index.csv` : `case` (dossier), `orientation` (`aleatoires`), `angle_deg` (élévation α de
l'axe), `azimut_deg` (ψ), `d_um`, `dxy_um` et `dz_um` (écarts latéral et axial), `rep`, `seed`,
`hologram_bmp`, `positions_csv`, puis `x1_m, y1_m, z1_m, theta1_deg, phi1_deg` et de même pour la
bactérie 2 (X colonnes, Y lignes, Z distance au capteur, en mètres).

## Analyse

`report_bacteria_pairs/etude_paires_aleatoires.py` (résultats dans
`report_bacteria_pairs/resultats_aleatoires_K25/`, voir le RAPPORT.md de l'étude).
