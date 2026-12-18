# Meilleurs réglages de localisation par densité — bactéries et billes

2026-12-16. Demande de Simon : pour chaque N, sur les bactéries (films SIMU FILM STATISTIQUE) et les billes
(SPHERE_PSP), trouver le meilleur critère de focus et le meilleur K, avec l'erreur XY, l'erreur Z, le F1, la
précision et le rappel. Réglages imposés :
- sum_size = taille de l'objet ;
- passe-haut de 15 pixels ;
- trois passe-bas : aucun, NA 0,9 (244 pixels), 150 pixels.
S'y ajoute une analyse des trajectoires des bactéries.

**Avertissement.** Ces scores sont des plafonds. Les hologrammes simulés n'ont ni la pupille de l'objectif, ni
le fond structuré du réel, et leur bruit est blanc (`report_bruit_reel/RAPPORT.md`). Un jeu au rendu réaliste
existe maintenant : `HOLOGRAM_DATA/SIMULATION/SIMU FILM STATISTIQUE FOND REEL`. Il reste à le mesurer.

## Protocole

| | Bactéries | Billes |
|---|---|---|
| Jeu | SIMU FILM STATISTIQUE, N = 50, 100, 200 (films, trajectoires tirées des statistiques de Film REF 2) | SPHERE_PSP, N = 10 … 500 |
| Objets | bâtonnets 1,4-1,6 × 0,7-0,9 µm, n = 1,354, orientations variées | billes de polystyrène, rayon 0,95 µm, n = 1,58 |
| Position | 33 à 137 µm du capteur (distance volume-caméra 30 µm) | 20 à 120 µm |
| Volume reconstruit | 30 à 149,5 µm (`--z-debut 30`), 240 plans de 0,5 µm | 0 à 119,5 µm |
| sum_size | 9 (1,5 µm / 0,175 µm) | 11 (1,9 µm) |
| Hologrammes | les 10 premiers de chaque N | les 10 de chaque N |

Communs :
- seuil local MAD sans découpage adaptatif (mailles 64 × 64 × 25) ;
- K balayé sur 19 valeurs de 2,5 à 250 (suite géométrique) ;
- les 5 critères de focus × 3 passe-bas.

Les scores portent sur la zone à plus de 10 µm des bords. L'appariement est glouton, à 3 µm en XY et 5 µm en
Z (`report_benchmark/benchmark.py`). Les erreurs sont des moyennes quadratiques sur les paires appariées.

Lancement : `bash report_meilleurs_reglages/lancer.sh`, puis `python report_meilleurs_reglages/synthese.py`.
Durée : 3 h 30 sur la machine de développement (18 h 23 - 21 h 56).

## Bactéries

### Meilleur réglage de chaque N

| N | Focus | Passe-bas | K | F1 | Précision | Rappel | Erreur XY (µm) | Erreur Z (µm) | Biais Z (µm) |
|---|---|---|---|---|---|---|---|---|---|
| 50 | SUM_OF_GRADIENT | aucun | 32 | 1,000 | 1,000 | 1,000 | 0,026 | 0,113 | −0,056 |
| 100 | SUM_OF_GRADIENT | aucun | 42 | 1,000 | 1,000 | 1,000 | 0,032 | 0,127 | −0,066 |
| 200 | TENEGRAD | 244 | 15 | 0,998 | 1,000 | 0,997 | 0,067 | 0,204 | −0,041 |

Réglage unique, le meilleur en moyenne sur les trois N : **TENEGRAD, passe-bas 244, K = 15**. Il donne un F1 de
1,000, 0,999 et 0,998 à N = 50, 100 et 200.

### Meilleur réglage de chaque critère de focus

| Focus | N | Passe-bas | K | F1 | Précision | Rappel | Erreur XY (µm) | Erreur Z (µm) |
|---|---|---|---|---|---|---|---|---|
| SUM_OF_VARIANCE | 50 | aucun | 32 | 1,000 | 1,000 | 1,000 | 0,024 | 0,115 |
| | 100 | 244 | 54 | 1,000 | 1,000 | 1,000 | 0,032 | 0,130 |
| | 200 | 244 | 25 | 0,997 | 0,998 | 0,997 | 0,058 | 0,193 |
| TENEGRAD | 50 | aucun | 15 | 1,000 | 1,000 | 1,000 | 0,031 | 0,135 |
| | 100 | aucun | 19 | 1,000 | 1,000 | 1,000 | 0,035 | 0,135 |
| | 200 | 244 | 15 | 0,998 | 1,000 | 0,997 | 0,067 | 0,204 |
| SUM_OF_GRADIENT | 50 | aucun | 32 | 1,000 | 1,000 | 1,000 | 0,026 | 0,113 |
| | 100 | aucun | 42 | 1,000 | 1,000 | 1,000 | 0,032 | 0,127 |
| | 200 | aucun | 25 | 0,998 | 0,998 | 0,997 | 0,074 | 0,222 |
| SUM_OF_LAPLACIAN | 50 | 150 | 32 | 0,989 | 0,984 | 0,995 | 0,094 | 0,142 |
| | 100 | 150 | 32 | 0,976 | 0,985 | 0,968 | 0,113 | 0,219 |
| | 200 | 150 | 19 | 0,955 | 0,943 | 0,967 | 0,165 | 0,293 |
| SUM_OF_INTENSITY | 50 | aucun | 25 | 1,000 | 1,000 | 1,000 | 0,047 | 0,319 |
| | 100 | aucun | 32 | 0,998 | 1,000 | 0,996 | 0,069 | 0,393 |
| | 200 | aucun | 19 | 0,997 | 1,000 | 0,994 | 0,078 | 0,299 |

### Plage de K utilisable

K pour lesquels F1 ≥ 0,99 aux trois densités. La grille de K est géométrique, de rapport 1,29.

| Focus | Aucun passe-bas | Passe-bas 150 | Passe-bas 244 |
|---|---|---|---|
| SUM_OF_VARIANCE | 32-42 | 42 | 42 |
| TENEGRAD | 15 | 15 | 15-19 |
| SUM_OF_GRADIENT | 32-42 | 32-42 | 32-42 |
| SUM_OF_INTENSITY | 25 | 25 | 25 |
| SUM_OF_LAPLACIAN | aucun | aucun | aucun |

### Lecture

- **Variance, Tenengrad et Gradient se valent** : F1 ≥ 0,997 à toutes les densités, erreur XY de 0,02 à
  0,07 µm, erreur Z de 0,11 à 0,22 µm. Les écarts entre eux sont de l'ordre d'une ou deux bactéries sur
  1 600, donc dans le bruit de l'échantillon.
- **Le passe-bas ne change presque rien** : à chaque N, les trois passe-bas donnent le même F1 à 0,001 près
  au meilleur (focus, K). Le passe-bas 244 (NA 0,9) est le plus sûr. Il ne retire que du bruit, puisque le
  signal réel s'arrête à la pupille.
- **SUM_OF_INTENSITY** détecte aussi bien, mais place les bactéries 2 à 3 fois moins bien en Z (0,30-0,39 µm).
- **SUM_OF_LAPLACIAN** est le seul critère qui se dégrade avec la densité (F1 0,955 à N = 200).
- **K optimal** : environ 15 pour Tenengrad, 25 à 40 pour Variance et Gradient. Il dépend du critère, car
  chaque critère donne au fond une dispersion différente. Il dépend peu de la densité.
- Le biais en Z est de −0,04 à −0,07 µm, celui de `report_benchmark/RAPPORT.md`.

## Billes

### Meilleur réglage de chaque N

| N | Focus | Passe-bas | K | F1 | Précision | Rappel | Erreur XY (µm) | Erreur Z (µm) | Biais Z (µm) |
|---|---|---|---|---|---|---|---|---|---|
| 10 | SUM_OF_VARIANCE | 244 | 90 | 0,984 | 0,970 | 1,000 | 0,019 | 2,05 | −2,03 |
| 20 | SUM_OF_GRADIENT | 244 | 194 | 0,989 | 0,986 | 0,992 | 0,043 | 2,21 | −2,21 |
| 30 | SUM_OF_GRADIENT | aucun | 150 | 0,986 | 0,985 | 0,987 | 0,036 | 2,16 | −2,15 |
| 40 | SUM_OF_GRADIENT | aucun | 116 | 0,994 | 0,994 | 0,994 | 0,058 | 2,18 | −2,17 |
| 50 | SUM_OF_GRADIENT | 244 | 116 | 0,997 | 0,997 | 0,997 | 0,039 | 2,22 | −2,22 |
| 100 | SUM_OF_GRADIENT | aucun | 70 | 0,994 | 0,998 | 0,990 | 0,041 | 2,20 | −2,19 |
| 200 | SUM_OF_GRADIENT | 244 | 42 | 0,992 | 1,000 | 0,984 | 0,080 | 2,26 | −2,25 |
| 300 | SUM_OF_GRADIENT | 244 | 25 | 0,988 | 0,987 | 0,988 | 0,128 | 2,25 | −2,22 |
| 400 | SUM_OF_GRADIENT | 244 | 25 | 0,972 | 0,983 | 0,962 | 0,143 | 2,26 | −2,24 |
| 500 | SUM_OF_GRADIENT | 244 | 19 | 0,943 | 0,927 | 0,961 | 0,135 | 2,26 | −2,23 |

Réglage unique (`reglage_unique.csv`) : SUM_OF_GRADIENT, passe-bas 244, K = 25. Le F1 va de 0,915 à 0,988 selon
N, et la précision tombe à 0,85-0,92 aux faibles densités.

### Lecture

- **SUM_OF_GRADIENT est le meilleur critère pour les billes** à 9 densités sur 10. Variance et Tenengrad
  suivent de près jusqu'à N = 300 (F1 ≥ 0,98). L'intensité décroche au-delà de N = 200 (F1 0,86 à N = 500), le Laplacien dès N = 200 (0,90).
- **Le K optimal dépend fortement de la densité** : 90 à 190 à N ≤ 20, 70 à N = 100, 20 à 25 à N ≥ 300. Aucun K ne
  donne F1 ≥ 0,95 à toutes les densités, quel que soit le critère. Plus il y a de billes, plus les franges
  gonflent le MAD local du fond, et plus K doit baisser. Les billes, très contrastées (n = 1,58), ont un K
  optimal plus grand que les bactéries.
- **Le biais en Z de −2,0 à −2,3 µm est physique, pas un défaut du réglage.** Une bille de polystyrène dans
  l'eau fait lentille boule, et sa focale (m·a / (2(m − 1)) ≈ 3 µm du centre) attire le critère de focus
  (`report_mie/RAPPORT.md`). Pour des positions absolues, il faut retrancher ce biais. Il est stable : 2,2 µm
  à ± 0,1 µm à partir de N = 20 avec Gradient.
- Le passe-bas joue peu : au meilleur (focus, K), les trois passe-bas sont à 0,015 de F1 l'un de l'autre.
  Le passe-bas 244 est le meilleur ou à égalité à 8 densités sur 10. Le passe-bas 150 n'est jamais le
  meilleur.

## Trajectoires des bactéries

`analyse_trajectoires.py` passe chaque film entier (100 images) dans `holotracker_cli.py`, au meilleur réglage de
son N : Locate, puis Link (trackpy, rayon 5 µm, mémoire 3 images, sans longueur minimale). Le CLI travaille
comme le logiciel : chaque image est divisée par **l'hologramme moyen du film**. Le balayage, lui, divisait
chaque image par sa propre moyenne.

### Détection sur le film entier

| N | Précision | Rappel | F1 | Erreur XY (µm) | Erreur Z (µm) | Biais Z (µm) |
|---|---|---|---|---|---|---|
| 50 | 0,970 | 0,985 | 0,977 | 0,145 | 0,206 | −0,04 |
| 100 | 0,987 | 0,960 | 0,973 | 0,118 | 0,242 | −0,05 |
| 200 | 0,991 | 0,946 | 0,968 | 0,148 | 0,258 | −0,03 |

C'est moins bon que le balayage (F1 ≥ 0,998, erreur XY 0,03-0,07 µm). L'erreur XY médiane est de 0,07-0,08 µm,
mais la queue est longue : 0,2-0,25 µm au 90e centile, 0,36-0,45 µm au 99e. **La cause est l'hologramme moyen du
film.** Une bactérie qui bouge peu y laisse son empreinte, et la division l'efface en partie :

| N | Rappel nageuses | Rappel non-nageuses | Bactéries déplacées de moins de 2 µm sur le film | Les autres |
|---|---|---|---|---|
| 50 | 1,000 | 0,982 | 0,976 | 0,989 |
| 100 | 0,991 | 0,955 | **0,828** | 0,986 |
| 200 | 0,992 | 0,939 | **0,853** | 0,970 |

Le rappel ne dépend pas du rang de l'image dans le film : 0,985 puis 0,984 à N = 50 sur les images 1-10 puis
11-100, et 0,955 puis 0,945 à N = 200. C'est l'effet que viserait un nettoyage de l'hologramme moyen : retirer
plan par plan les objets au point, puis revenir au capteur.

### Suivi

| | N = 50 | N = 100 | N = 200 |
|---|---|---|---|
| Trajectoires vraies / trajectoires Link d'au moins 20 images | 59 / 57 | 101 / 102 | 211 / 214 |
| Trajectoires Link pures à 95 % ou plus | 100 % | 99 % | 98 % |
| Nageuses suivies à 80 % ou plus par une seule trajectoire | 100 % | 73 % | 94 % |
| Non-nageuses suivies à 80 % ou plus par une seule trajectoire | 87 % | 71 % | 68 % |
| Fragments par bactérie, nageuses / non-nageuses | 1,09 / 1,18 | 1,13 / 1,43 | 1,16 / 1,46 |
| Changements de numéro par bactérie, nageuses / non-nageuses | 0,2 / 0,7 | 0,4 / 1,1 | 0,2 / 1,0 |

- **Link ne mélange presque jamais deux bactéries** : la pureté médiane vaut 1, même à N = 200.
- **Les trajectoires se coupent là où la détection manque.** Ce sont surtout les non-nageuses lentes, celles
  que l'hologramme moyen efface (tableau précédent). Une absence de plus de 3 images coupe la trajectoire.
  La couverture médiane reste de 1 : la plupart des bactéries sont suivies en entier, et une minorité est
  coupée en deux ou trois.
- Le creux des nageuses à N = 100 (73 %) porte sur 15 nageuses : 4 sont suivies à moins de 80 %.

### Dynamique mesurée sur les trajectoires Link

Les trajectoires Link d'au moins 20 points passent dans `statistiques_dynamique.py`, comme le film réel. Elles
sont classées nageuses ou non d'après leur bactérie vraie majoritaire.

| | N = 50 vraie / Link | N = 100 vraie / Link | N = 200 vraie / Link |
|---|---|---|---|
| Vitesse médiane des nageuses (µm/image) | 0,963 / 0,961 | 1,110 / 1,119 | 0,960 / 0,941 |
| CV de la vitesse | 0,198 / 0,212 | 0,203 / 0,203 | 0,219 / 0,227 |
| D_r (rad²/image) | 0,0064 / 0,0066 | 0,0165 / 0,0178 | 0,0156 / 0,0162 |
| Angle par image, médiane (°) | 2,3 / 2,9 | 2,2 / 2,8 | 2,2 / 3,9 |
| Virages | 10 / 9 | 16 / 16 | 40 / 46 |
| Rectitude sur 25 images | 0,980 / 0,979 | 0,987 / 0,984 | 0,986 / 0,978 |
| D_xy des non-nageuses (µm²/image) | 0,0066 / 0,0065 | 0,0068 / 0,0075 | 0,0069 / 0,0071 |
| D_z des non-nageuses (µm²/image) | 0,0072 / 0,0068 | 0,0068 / 0,0088 | 0,0073 / 0,0086 |
| σ_z de localisation des non-nageuses (µm) | 0 / 0,12 | 0,02 / 0,13 | 0,02 / 0,14 |

- **La dynamique des nageuses est bien retrouvée** : vitesse à 2 % près, CV, D_r à 8 % près, rectitude,
  nombre de virages.
- Le bruit de localisation augmente l'angle par image (2,8-3,9° au lieu de 2,2-2,3°). À N = 200, il crée
  6 virages de trop sur 46.
- **D_z des non-nageuses est surestimé de 18 à 29 %** à N = 100 et 200. Le σ_z de localisation (0,12-0,14 µm)
  s'ajoute au mouvement. C'est la signature vue sur Film REF 2, où D_z mesuré valait 3 fois D_xy.
- D_xy reste juste à 10 % près.

## Fichiers

- `lancer.sh`, `commandes.txt`, `journal_balayage.txt` : le balayage et sa sortie ;
- `resultats_ss*_…/` : sorties de `benchmark.py` pour chaque (jeu, focus, passe-bas), dont `balayage_K.csv` ;
- `synthese.py` → `tous_reglages.csv`, `meilleur_par_N.csv`, `meilleur_par_focus.csv`, `reglage_unique.csv`,
  `f1_vs_N.png`, `erreurs_vs_N.png` ;
- `analyse_trajectoires.py`, `journal_trajectoires.txt` → `trajectoires/` (`locate.csv` et `tracks.csv` de
  chaque N, `suivi_par_N.csv`, `suivi_par_bacterie.csv`, `dynamique_link_vs_verite.csv`), et
  `report_bacteria_dynamics/statistiques/trajectoires_LINK_SIMU_STAT_N<N>.csv`.
