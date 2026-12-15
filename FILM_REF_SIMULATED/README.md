# FILM_REF_SIMULATED — films holographiques simulés de bactéries en mouvement

Films de 100 hologrammes au format du film réel `Film REF/bacteria` : BMP 8 bits 1024 × 1024, 0,175 µm/pixel
(pixel de 7 µm, grossissement × 40), λ = 660 nm, milieu d'indice 1,33. Ils se traitent comme le film réel, dans
HoloTracker Locate puis Link.

- Dynamique et mouvement des bactéries en bref : `DYNAMIQUE_BACTERIES.md`.
- Analyse complète et vérifications : `report_bacteria_dynamics/RAPPORT.md`.

**Simulation** (commune à tous les films) :
- **Optique** : BPM multi-tranches (`Simu-Bacteria-Holograms`, `real_simulation.simulate_frame`), pas de 0,5 µm,
  upscale XY 4 et Z 4.
- **Bactéries** : bâtonnets de 1,4–1,6 × 0,7–0,9 µm (longueur bout à bout × épaisseur, tirées pour chaque bactérie),
  indice 1,354.
- **Image** : bruit capteur gaussien σ = 0,015 du fond, puis conversion en BMP au gris moyen du film réel (120).
- **Pas de fond fixe** : le fond est plat, la division par l'hologramme moyen n'a rien à retirer.

## Films : les trajectoires réelles de Film REF 2, rejouées

| Dossier | Images de Film REF 2 | Trajectoires gardées / détectées | Fantômes retirés | Courtes retirées | Nageuses | Bactéries/image |
|---|---|---|---|---|---|---|
| `replay_film_REF_2_0011` | 11–110 | 41 / 117 | 10 | 66 | 4 | 38 |
| `replay_film_REF_2_1621` | 1621–1720 | 72 / 189 | 53 | 64 | 17 | 55 |
| `replay_film_REF_2_2591` | 2591–2690 | 69 / 158 | 41 | 48 | 11 | 59 |

Seul Film REF 2 (3000 images) est simulé. Film REF n'a que 100 images : avec des trajectoires d'au moins
100 images, il n'en resterait que les bactéries suivies du début à la fin.

Générateur : `Simu-Bacteria-Holograms/SIMU_FILM_REF/generate_film_ref_replay.py`. Chaque trajectoire détectée sur
le film réel (Locate + Link) est rejouée aux mêmes positions et aux mêmes images.

- **Nageuses** : positions légèrement lissées (régression du second degré sur ± 3 images). Bâtonnet aligné sur la
  vitesse, ce qui est une hypothèse.
- **Immobiles** : positions de Link **sans lissage**. Elles gardent le mouvement réel, mais aussi le bruit de
  localisation de Locate : en Z, saut médian de 0,14 à 0,16 µm d'une image à l'autre, et 46 à 98 sauts de plus de
  1 µm par film. Orientation diffusive tirée au hasard.
- **Trous de Link** (images manquées, tolérées par la mémoire) : comblés par interpolation linéaire.
- **Fenêtres de Film REF 2** : choisies pour leurs bonnes détections et leurs belles trajectoires (nageuses longues,
  demi-tours) par `report_bacteria_dynamics/choisir_fenetres.py`.

### Fantômes : comment ils sont repérés

Un fantôme est une re-détection de la même bactérie plus loin sur l'axe optique (fonction `fantomes`, sur tout le
film réel, positions brutes de Link). Une trajectoire F est le fantôme d'une trajectoire B si F remplit trois
conditions :

1. pendant au moins la moitié de ses images (et au moins 5), F est à moins de 2 µm de B en XY ;
2. F est à 3,5–11 µm de B en Z ;
3. F est beaucoup plus faible : son nombre de voxels médian est inférieur à 0,25 fois celui de B.

Ces seuils viennent de la mesure sur Film REF et Film REF 2 :
- dans les paires de trajectoires ainsi empilées, la plus faible n'a que 2 à 4 % des voxels de l'autre (médiane) ;
  dans 95 % des paires, elle en a moins de 9 à 13 % ;
- elle se trouve 4 à 11 µm plus loin du capteur dans 85 à 88 % des cas.

Deux objets empilés de taille comparable (rapport de voxels ≥ 0,25) sont gardés tous les deux. Ce critère complète
celui de `dynamique_bacteries.py` (moins de 1 µm en XY, 4 à 7,5 µm en Z), qui laisse passer une partie des fantômes.
Liste des fantômes retirés de chaque film : `fantomes_retires.csv`.

### Trajectoires courtes retirées

Ne sont gardées que les trajectoires d'au moins **100 images sur tout Film REF 2**, de la première à la dernière
détection, trous de mémoire de Link compris. Link (trackpy) tolère jusqu'à 3 images manquées ; ces trous sont comblés
par interpolation linéaire.

Les fragments et les détections perdues sont ainsi écartés. Une trajectoire longue peut cependant commencer ou finir
dans la fenêtre : il reste 8 à 20 apparitions ou disparitions en plein champ par film, soit 0,1 à 0,2 par image.

Allonger la mémoire de trackpy ne récupère presque rien. Mesuré sur Film REF : 52 trajectoires complètes avec une
mémoire de 3 images, 56 à 57 avec 10 ou 20 images ; la prédiction par la vitesse fait moins bien. La mémoire de Link
reste donc à 3 images.

### Pas de chevauchement

Deux bâtonnets ne sont jamais à moins de 0,2 µm l'un de l'autre (écart entre leurs surfaces). Des bactéries trop
proches seraient écartées par une correction lissée dans le temps, sans saut. Après le filtrage, aucune n'en a eu
besoin : l'écart minimal est de 0,65 à 1,76 µm selon le film.

La correction appliquée à chaque point est dans la colonne `SEPARATION (um)`. Contrôle :
`SIMU_FILM_REF/verifier_ecarts.py`, résultat dans `ecarts.csv`.

Les rejeux n'ont presque pas de bactéries proches : 0,05 à 0,08 paire par image sous la résolution (centres à moins
de 2,1 µm en XY et 5,3 µm en Z).

Le film réel ne dit pas pour autant que les bactéries s'évitent. Des bactéries proches sont justement celles que la
détection fusionne ou perd ; leurs trajectoires coupées sont alors retirées par le filtrage.

## Fichiers de chaque film

- `holo_000.bmp` … `holo_099.bmp`.
- `verite_terrain.csv` : une ligne par bactérie et par image.
  - Colonnes de HoloTracker Link : `HOLOGRAM NUMBER` (à partir de 1), `X/Y/Z POSITION (m)`, `TRAJECTORY NUMBER`.
    `TRAJECTORY NUMBER` est le numéro de la trajectoire réelle dans `report_bacteria_dynamics/resultats_<film>/`.
  - Colonnes ajoutées :
    - `SOURCE HOLOGRAM NUMBER` : image du film réel ;
    - `SWIMMER`, `ALIGNED ON VELOCITY`, `SPEED (um/frame)` ;
    - `THETA (deg)`, `PHI (deg)` : axe du bâtonnet, φ compté depuis Z ;
    - `LENGTH (m)`, `THICKNESS (m)` ;
    - `SEPARATION (um)`.
- `fantomes_retires.csv` : fantômes de la fenêtre, avec la bactérie dont ils sont le fantôme, l'écart en Z et les
  voxels.
- `parametres.json` : paramètres du film, bilan du filtrage et de l'écartement.
- `trajectoires.png` : vérité terrain en XY et en XZ.

Repère : X = colonnes, Y = lignes (repère d'HOLOTRACKER), Z = distance au capteur.

## Films supprimés

Supprimés le 2026-12-11 à la demande de Simon :
- `replay_film_REF` : Film REF n'est plus simulé ;
- les films du modèle empirique (`film_REF_N84_1`, `_2`, `film_REF2_N76_1`, `_2`, `film_REF_N100` … `N500`).

À propos du modèle empirique : il déplaçait des morceaux de trajectoires réelles. Il gardait
deux défauts : ses morceaux comprenaient fantômes et fragments, et des bactéries y disparaissaient en plein champ.
Le générateur `generate_film_ref_simulated.py` est conservé.
