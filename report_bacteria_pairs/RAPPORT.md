# Séparation de deux bactéries proches : BACTERIA_PAIRS (et SPHERE_PAIRS)

Scripts : `etude_separation_paires.py` (mesure et classement), `figures_artefacts.py` (artefacts et vues).
Résultats : `resultats_K25/`, plus `resultats_K25/min_voxels_200/` pour la variante avec filtre de taille.
Exécuté le 2026-12-06.

## Question

À partir de quelle distance HOLOTRACKER Locate voit-il deux bactéries voisines comme deux objets ? Comment cette
distance dépend-elle de la direction de la paire et de l'orientation des bactéries ? Et que voit-on quand la
séparation échoue ?

## Données et réglages

- **Données** :
  - `SIMULATED HOLO/BACTERIA_PAIRS` : 4 991 hologrammes, bâtonnets de 1,5 × 0,8 µm, quatre classes d'orientation ;
  - `SIMULATED HOLO/SPHERE_PAIRS` : 1 130 hologrammes, billes de 2 µm.

  Chaque hologramme contient une seule paire, au centre de l'image, à Z = 50 µm du capteur. L'axe de la paire
  est dans le plan XZ, à l'angle α (0° : latéral selon X ; 90° : axial selon Z). La distance centre à centre d
  va de 0,8 à 20 µm (billes : de 2 à 20 µm). Il y a 10 hologrammes par cas, plus 10 témoins à un seul objet par
  classe. Voir le `README_HOLOTRACKER.md` de chaque jeu.
- **Pipeline** : les réglages de l'article, fixés une fois pour tout le jeu.
  - 200 plans de 0,5 µm depuis le capteur, filtre passe-haut seul (15) ;
  - SUM_OF_VARIANCE avec `sum_size` 9 ;
  - seuil local MAD, mailles de 64 × 64 × 25 voxels, K = 25 ;
  - CCL3D en connexité 26, barycentres ;
  - pas de filtre de taille des composantes, comme le GUI.
- **Classement** (protocole des README) :
  - on garde les détections dans une boîte de ±15 µm autour du milieu de la paire ;
  - la paire est **résolue** si la boîte contient exactement 2 détections, chacune du côté de sa bactérie par
    rapport au plan médiateur, à moins de 3 µm en XY et 5 µm en Z d'elle ;
  - sinon : 0, 1 (fusion), 2 mal placées ou > 2 détections.

```
python report_bacteria_pairs/etude_separation_paires.py                      # ~1 h, GPU
python report_bacteria_pairs/etude_separation_paires.py --sans-mesure --min-voxels 200
python report_bacteria_pairs/figures_artefacts.py --vues                     # ~2 min, GPU
```

## 1. Témoins : un objet seul est bien détecté

| classe | détectés | fragmentés | erreur X / Y / Z (moyenne, µm) | σ Z (µm) | voxels | largeur à mi-hauteur X / Y / Z (µm) |
|---|---:|---:|---|---:|---:|---|
| couchées perpendiculaires | 10/10 | 0 | −0,006 / 0,001 / −0,085 | 0,084 | 1 968 | 1,59 / 1,62 / 1,98 |
| couchées axe X | 10/10 | 0 | 0,000 / −0,005 / −0,075 | 0,057 | 1 977 | 1,62 / 1,59 / 1,88 |
| debout | 10/10 | 0 | −0,003 / 0,003 / −0,069 | 0,041 | 1 765 | 1,58 / 1,58 / 1,91 |
| aléatoires | 10/10 | 0 | −0,003 / −0,002 / −0,061 | 0,032 | 1 878 | 1,59 / 1,59 / 2,14 |
| billes | 10/10 | **4** | −0,002 / −0,003 / **−0,658** | 0,037 | 8 318 | 1,59 / 1,60 / **7,51** |

- **Une bactérie seule ne produit jamais de fausse détection.** On retrouve le biais en Z d'environ −0,07 µm du
  benchmark.
- **La réponse de focus est étroite** : 1,6 µm en XY et 2 µm en Z (largeur à mi-hauteur). Si la séparation ne
  dépendait que de cette largeur, deux bactéries se sépareraient dès 2 à 3 µm. Ce n'est pas le cas (section 2).
- **La bille de 2 µm ne sert pas de témoin propre** :
  - elle se fragmente 4 fois sur 10 ;
  - son biais en Z vaut −0,66 µm ;
  - sa réponse s'étire sur 7,5 µm en Z.

  Ses courbes ne se comparent donc pas directement à celles des bactéries.

## 2. Distance de séparation

d50 / d90 : distance centre à centre à partir de laquelle 50 % / 90 % des paires sont résolues (interpolation
linéaire, 10 paires par point).

**d50 (µm), réglages du GUI**

| classe | 0° | 15° | 30° | 45° | 60° | 75° | 90° |
|---|---:|---:|---:|---:|---:|---:|---:|
| couchées perpendiculaires | 6,5 | 6,6 | 7,6 | 9,0 | 13,1 | 20,0 | > 20 |
| couchées axe X | 3,8 | 3,8 | 4,4 | 5,2 | 6,0 | 10,6 | > 20 |
| debout | 6,4 | 6,3 | 6,7 | 8,9 | 11,2 | 16,9 | > 20 |
| aléatoires | 5,5 | 5,8 | 6,6 | 7,7 | 12,0 | 15,0 | > 20 |
| billes | 8,9 | > 20 | 8,9 | 6,6 | 9,2 | 17,5 | > 20 |

**d90 (µm), réglages du GUI**

| classe | 0° | 15° | 30° | 45° | 60° | 75° | 90° |
|---|---:|---:|---:|---:|---:|---:|---:|
| couchées perpendiculaires | 6,9 | 7,0 | 8,0 | 9,8 | 14,6 | > 20 | > 20 |
| couchées axe X | 4,5 | 4,7 | 4,9 | 5,8 | 9,0 | 11,7 | > 20 |
| debout | 6,9 | 6,9 | 7,7 | 9,8 | 13,5 | 19,4 | > 20 |
| aléatoires | 6,5 | 6,8 | 7,5 | 9,3 | 14,4 | 19,0 | > 20 |
| billes | > 20 | > 20 | 10,0 | > 20 | 17,5 | 19,5 | > 20 |

Figures : `taux_resolution_vs_d.png`, `taux_resolution_vs_surfaces.png`, `d50_d90_vs_alpha.png`,
`repartition_detections.png`, `biais_attraction.png`, `aleatoires_orientation.png`.

- **En latéral, la séparation se fait vers 6,5 µm**, soit environ quatre fois la largeur de la réponse. Le passage
  est brutal : 0 paire résolue sur 10 à 6 µm, 10 sur 10 à 7 µm (couchées perpendiculaires, α = 0°).
- **En axial, aucune paire n'est résolue jusqu'à 20 µm**, la plus grande distance simulée.
- **Entre les deux, d50 croît régulièrement avec α.**
- **Les bactéries couchées selon X se séparent mieux** (3,8 µm) que les autres classes (6,5 µm), alors qu'elles sont
  bout à bout, donc plus proches surface à surface. La section 3 en propose l'explication.
- **Les paires fusionnées** donnent une composante de 2 à 5 fois la taille d'une bactérie seule, plus que la somme
  des deux. Ce n'est pas seulement l'union des deux bactéries : une autre structure s'y ajoute (section 3).

## 3. Ce que l'on voit : franges et fantômes

### Le mécanisme : la réponse de focus d'une bactérie a la forme d'un sablier

`vues_franges.png` et `vues_laterales.png` montrent le volume de focus divisé par le seuil local : tout ce qui
dépasse 1 est détecté, et le contour cyan marque la limite.

- **Le sablier.** Autour d'une bactérie seule, le critère de focus forme deux cônes, l'un au-dessus et l'autre
  au-dessous du plan focal. Ce sont les franges de diffraction défocalisées. Leur valeur reste vers 0,3 fois le
  seuil : seules, elles ne sont jamais détectées.
- **Les cônes de deux bactéries proches se croisent, et leurs contributions s'additionnent.** Là où elles
  dépassent le seuil, une composante apparaît sans bactérie.

**Paire latérale** (`vues_laterales.png`, couchées côte à côte) :

| d | ce que l'on voit |
|---|---|
| 3 µm | les cônes se croisent juste au-dessus et au-dessous de la paire, et le croisement **relie les deux bactéries** en une seule composante, alors qu'elles sont **nettement séparées dans leur plan focal** (coupe XY). C'est la fusion. |
| 5–6 µm | le croisement s'éloigne vers ±10 µm en Z : les bactéries sont détectées séparément, mais deux **fantômes** apparaissent sur l'axe, au-dessus et au-dessous. La boîte contient alors plus de 2 détections, et la paire n'est pas comptée comme résolue. |
| ≥ 7 µm | le croisement est trop loin et trop faible : plus rien ne dépasse le seuil. |

**Paire axiale** (`vues_franges.png`, debout empilées selon Z) :

| d | ce que l'on voit |
|---|---|
| 5–10 µm | les cônes remplissent l'espace entre les deux bactéries : **une seule composante** (fusion). |
| 15 µm | le pont se rompt en fragments au plan médian. |
| 20 µm | les deux bactéries sont isolées, mais un **anneau de franges** d'environ 2,5 µm de rayon entoure l'axe au plan médian : 15 petites composantes dans l'exemple montré. |

**Un modèle géométrique rend compte des deux cas.** Le demi-angle des cônes, lu sur les figures, est d'environ 13°
(tan ≈ 0,25).
- **Paire latérale** : les cônes se croisent sur l'axe à z ≈ ±d / (2 tan θ) ≈ ±2d. Cela donne ±10 µm pour
  d = 5 µm et ±7,5 µm pour d = 3,5 µm (`vues_fantomes.png`, classe aléatoire), conformément aux vues.
- **Paire axiale** : les deux cônes coaxiaux se recouvrent au plan médian, sur un anneau de rayon
  (d/2) tan θ ≈ 2,5 µm à d = 20 µm. C'est l'anneau observé.

**Pourquoi les bactéries couchées selon X se séparent mieux : une hypothèse.** Le cône est plus étroit dans la
direction où l'objet est le plus large, car la diffraction s'y ouvre moins. Couchée selon X, la bactérie mesure
1,5 µm dans la direction de la paire, contre 0,8 µm pour les autres classes. Les cônes se croisent alors plus
loin, là où ils sont plus faibles. Cela expliquerait le d50 de 3,8 µm contre 6,5 µm. **Ce n'est pas vérifié** :
il faudrait mesurer l'ouverture du cône selon X et selon Y sur les témoins.

### Fréquence et distance de disparition des artefacts

On appelle artefact une détection attribuée à aucune bactérie, où qu'elle soit dans le volume. Beaucoup sont sur
l'axe de la paire, à plus de 15 µm en Z, donc hors de la boîte du classement. Une composante qui recouvre les
deux bactéries est comptée comme une fusion, pas comme un artefact. On distingue :
- les **franges** : moins de 200 voxels ;
- les **fantômes** : 200 voxels ou plus, c'est-à-dire de la taille d'une bactérie (environ 1 900 voxels).

Sur l'ensemble des paires de bactéries, 21 à 25 % des hologrammes montrent au moins une frange et 6 à 8 % au moins
un fantôme. Pour les témoins à une seule bactérie, ces deux taux sont nuls.

**Distance à partir de laquelle l'artefact touche au plus 1 hologramme sur 10 à toutes les distances
suivantes** (µm ; `artefacts_distance_max.csv`, `artefacts_vs_d.png`)

| franges | 0° | 15° | 30° | 45° | 60° | 75° | 90° |
|---|---:|---:|---:|---:|---:|---:|---:|
| couchées perpendiculaires | 7 | 7 | 8 | 10 | 15 | ≥ 20 | ≥ 20 |
| couchées axe X | 5 | 5 | 5 | 6 | 10 | 12 | ≥ 20 |
| debout | 7 | 7 | 8 | 10 | 15 | ≥ 20 | ≥ 20 |
| aléatoires | 7 | 7 | 8 | 10 | 15 | ≥ 20 | ≥ 20 |

| fantômes | 0° | 15° | 30° | 45° | 60° | 75° | 90° |
|---|---:|---:|---:|---:|---:|---:|---:|
| couchées perpendiculaires | 6 | 7 | 7 | 10 | 12 | jamais | ≥ 20 |
| couchées axe X | 3 | 3 | 3,5 | 3,5 | jamais | jamais | ≥ 20 |
| debout | 6 | 6 | 7 | 8 | 12 | 15 | ≥ 20 |
| aléatoires | 6 | 6 | 7 | 8 | jamais | jamais | ≥ 20 |

« Jamais » : touche au plus 1 hologramme sur 10 à toutes les distances. « ≥ 20 » : encore présent à la plus grande
distance simulée.

- **En latéral, les artefacts disparaissent au-delà de 7 µm** (5 µm pour les bactéries couchées selon X). C'est la
  distance de séparation de la section 2 : **en latéral, la limite de séparation est fixée par les artefacts du
  croisement des cônes, pas par la largeur de la réponse.**
- **En axial, les artefacts persistent au-delà de 20 µm.** D'après le modèle géométrique, l'anneau du plan médian
  est à d/2 de chaque bactérie. Il pourrait donc persister jusqu'à ce que d/2 dépasse la portée des cônes, soit
  vers 25 à 30 µm. **C'est une extrapolation** : pour la vérifier, il faudrait régénérer des paires axiales
  jusqu'à 40 µm.
- **Fenêtre glissante.** Pour une paire inclinée, les artefacts n'apparaissent que dans une plage de d, qui se
  décale vers les grandes distances quand α augmente (`artefacts_vs_d.png`). Aux petites distances, la fusion les
  absorbe.
- Billes : franges à toutes les distances. Elles viennent en partie de la fragmentation d'une bille seule (4
  témoins sur 10).

## 4. Variante : filtre de taille à 200 voxels

Ignorer les composantes de moins de 200 voxels supprime les franges, mais pas les fantômes. Il resterait à vérifier
qu'un tel filtre ne fait pas perdre de vraies bactéries dans les jeux N* : une bactérie seule y fait au moins 1 700
voxels.

| d50 (µm), ≥ 200 voxels | 0° | 15° | 30° | 45° | 60° | 75° | 90° |
|---|---:|---:|---:|---:|---:|---:|---:|
| couchées perpendiculaires | 5,5 | 5,8 | 6,5 | 8,3 | 10,8 | 12,5 | > 20 |
| couchées axe X | 3,1 | 3,2 | 3,3 | 3,8 | 5,5 | 7,6 | > 20 |
| debout | 5,5 | 5,5 | 6,4 | 7,5 | 4,7* | 13,5 | 18,6 |
| aléatoires | 4,7 | 5,2 | 5,6 | 6,3 | 5,5 | 11,3 | 20,0 |
| billes | 5,6 | 5,5 | 6,3 | 6,5 | 8,9 | 17,5 | > 20 |

\* courbe non monotone (un sursaut à petite distance) : interpolation peu fiable.

- **Le gain est d'environ 1 µm en latéral.** Les fantômes restent, et ils fixent la limite.
- **Les billes en profitent le plus** : leur fragmentation produit de petites composantes, que le filtre supprime.
  Elles rejoignent alors les bactéries (5,5 µm à α = 0°).
- Les détections hors de la boîte passent de 1 118 à 320.

## Conclusions

1. **Une bactérie seule est parfaitement détectée** : 10 sur 10, sans fausse détection, erreur XY d'environ
   0,01 µm, biais Z d'environ −0,07 µm.
2. **Deux bactéries se séparent à partir d'environ 6,5 µm en latéral** (d90 environ 7 µm ; 3,8 µm pour des
   bactéries couchées bout à bout selon X), **et pas à 20 µm en axial.** Entre les deux, la distance de séparation
   croît régulièrement avec l'angle de la paire.
3. **La limite vient d'artefacts de la reconstruction, pas de la largeur de la réponse** (1,6 µm en XY).
   - La réponse de focus a la forme d'un sablier ; les cônes de deux bactéries proches s'additionnent là où ils se
     croisent.
   - En latéral, le croisement relie d'abord les deux bactéries (fusion), puis forme des fantômes sur l'axe.
   - En axial, il remplit l'espace entre les deux bactéries, puis forme un anneau de franges au plan médian.
4. **Les deux bactéries restent séparées dans leur plan focal** même quand la CCL3D les fusionne (d = 3 µm en
   latéral, coupes XY de `vues_laterales.png`). Une détection qui ne relie pas les voxels à travers Z séparerait
   donc mieux les paires latérales : les maxima locaux, ou une segmentation plan par plan. C'est la prochaine
   comparaison à faire.
5. **Un filtre de taille à 200 voxels** gagne environ 1 µm en latéral et supprime les franges, mais pas les
   fantômes.
6. **Pour l'article** : ces chiffres complètent la « séparation minimale d'environ 4 µm » du benchmark dense, qui
   mesurait autre chose. Le benchmark mesurait un rappel selon la distance au plus proche voisin : une paire
   fusionnée y compte encore une bactérie retrouvée sur deux, et ses fantômes n'apparaissent qu'en précision.
7. **Pour un UNet3D** :
   - les artefacts sont **déterministes** : ils tombent à des endroits fixés par la géométrie de la paire
     (croisements des cônes, plan médian) ;
   - un réseau peut donc les apprendre, à condition que son champ récepteur couvre les deux bactéries et leurs
     artefacts, soit environ 2d en Z : 15 à 40 µm, donc 30 à 80 plans ;
   - BACTERIA_PAIRS donne le point de comparaison avec les mêmes mesures : d50, d90, franges et fantômes par
     hologramme.

## Limites

- **Précision des taux** : 10 paires par point, donc un pas de 10 % ; intervalles de Wilson sur les figures. Les
  d50 sont précis à environ 0,5 µm près, au pas de la grille des distances.
- **Réglages** : un seul jeu (K = 25, seuil local MAD). Un K plus élevé réduirait franges et fantômes, au prix des
  bactéries couchées de faible contraste.
- **Classe aléatoire** : aux petites distances, les tirages sont biaisés vers des bâtonnets parallèles (README du
  jeu).
- **Plage axiale** : la distance simulée s'arrête à 20 µm ; la disparition des artefacts axiaux n'est pas mesurée.
- **Hypothèse non vérifiée** : l'explication de la meilleure séparation des bactéries couchées selon X.

## Fichiers

- `etude_separation_paires.py`, `figures_artefacts.py` : les deux scripts ;
- `journal_execution.txt`, `journal_min_voxels_200.txt`, `journal_artefacts.txt` : les sorties console ;
- `resultats_K25/` :
  - `index_traite.csv`, `detections.csv`, `largeurs_single.csv` : la mesure ;
  - `mesures.csv`, `taux_resolution.csv`, `d50_d90.csv`, `temoins_single.csv` : le classement, avec ses figures ;
  - `artefacts.csv`, `artefacts_detail.csv`, `artefacts_distance_max.csv`, `artefacts_vs_d.png`,
    `artefacts_taille.png` : les artefacts ;
  - `vues_franges.png`, `vues_laterales.png`, `vues_fantomes.png` : les vues ;
- `resultats_K25/min_voxels_200/` : le classement et les figures avec le filtre de taille.

## 2026-12-12 — jeu SPHERE_PAIRS (billes de 2 µm) supprimé

Le jeu `HOLOGRAM_DATA/SIMULATION/SPHERE_PAIRS` (billes de 2 µm, généré le 2026-12-06) a été
supprimé à la demande de l'auteur. La publication mesure la séparation des paires sur
`SPHERE_PAIRS_D08` uniquement : billes de 0,8 µm (l'épaisseur d'une bactérie), indice 1,354,
dont l'écart entre surfaces vaut simplement d − 0,8 µm. Les résultats de la classe « billes »
cités plus haut restent dans les dossiers `resultats_K*` mais ne peuvent plus être recalculés.

## 2026-12-15 — paires de bactéries quelconques (jeu léger, dans git)

`BACTERIA_PAIRS` (5 Go) ne tient pas dans git. Il est remplacé dans le dépôt par
`HOLOGRAM_DATA/SIMULATION/BACTERIA_PAIRS_ALEATOIRES` (~270 Mo). Ce jeu compte 30 paires par distance,
avec 10 distances de 2 à 20 µm. L'axe de chaque paire et l'orientation de ses deux bâtonnets sont tirés
au hasard, de façon isotrope (README du jeu). Le jeu répond à la question d'un vrai échantillon : à
partir de quelle distance deux bactéries quelconques sont-elles séparées ? Mêmes réglages et même
classement que ci-dessus : `etude_paires_aleatoires.py` réutilise `mesure()` et `classement()` de
`etude_separation_paires.py`.

Les bactéries ne se touchent jamais : l'écart entre surfaces vaut au moins 0,55 µm. Une première version
commençait à 1 µm, où les deux bactéries étaient au contact (écart < 0,2 µm). Ce point a été retiré, et le
jeu régénéré.

| d (µm) | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 10 | 14 | 20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| paires résolues / 30 | 0 | 1 | 2 | 3 | 13 | 22 | 25 | 27 | 26 | 30 |
| axe < 30° du plan XY | 0 | 0,06 | 0 | 0,08 | 0,92 | 0,92 | 1 | 1 | 1 | 1 |
| axe à plus de 60° | 0 | 0 | 0 | 0 | 0 | 0,33 | 0,20 | 0,50 | 0,43 | 1 |

- **d50 = 6,2 µm** pour deux bactéries quelconques. Avec les tirages de la première version, il valait
  6,0 µm : il est stable.
- **Les paires proches du plan XY se séparent brutalement entre 5 et 6 µm**, comme les classes fixes en
  latéral (d50 ≈ 6,5 µm à α = 0°).
- **Le taux plafonne vers 85 à 90 % entre 8 et 14 µm** : c'est la part des paires quasi axiales, qui ne
  se séparent qu'au-delà de 10 µm.
- **d90 n'est pas mesurable avec ce jeu.** Le taux atteint 0,90 à 10 µm puis redescend à 0,87 à 14 µm
  (26/30), si bien que d90 vaut 15,5 µm par interpolation. Avec les tirages de la première version, il
  valait 10 µm. Le plateau est trop proche de 90 % pour que 30 paires tranchent.
- **Sous 6 µm, peu de paires sont résolues** (au plus 3 sur 30). Elles fusionnent à 2 µm, et donnent
  souvent plus de deux détections entre 3 et 8 µm (franges et fantômes, section 3).
- **Aucune fausse détection hors de la boite** sur les 300 hologrammes.

**Accord avec l'ancien jeu.** On prédit le taux attendu à partir de la grille de `BACTERIA_PAIRS` : on prend
la classe `aleatoires`, angle par angle, et on pondère chaque angle α par cos α, la densité d'un axe
isotrope. Le taux mesuré sur le nouveau jeu est dans l'intervalle de Wilson à 95 % pour 8 distances sur 9
(14 µm n'existe pas dans l'ancienne grille). Seul écart : à 6 µm, 0,43 mesuré contre 0,26 prédit, au milieu
de la transition, où le taux varie le plus vite. Les deux tirages successifs ont donné le même écart à
6 µm. L'ancienne grille ne place l'axe que dans le plan XZ, par pas de 15° ; c'est une explication
possible, non vérifiée.

**Limite propre au tirage indépendant.** Chaque distance a ses propres 30 tirages. La part de paires
inclinées varie donc d'une distance à l'autre : l'élévation médiane va de 22° à 41°. Avec 30 paires, un taux
de 50 % est connu à ±18 points près (intervalle de Wilson à 95 %). Le d50 est robuste, pas le d90.

Fichiers : `etude_paires_aleatoires.py`, `journal_aleatoires.txt`, `resultats_aleatoires_K25/`
(`taux_par_distance.csv`, `taux_par_elevation.csv`, `d50_d90.csv`, `mesures.csv`,
`taux_resolution_aleatoires.png`).

### Variantes sur ce jeu : filtre passe-bas, critère TENEGRAD

Les 300 mêmes hologrammes sont repris avec trois réglages. Un seul réglage change à chaque fois, le reste
est celui de l'article. Le passe-bas met à zéro les fréquences au-delà de 150 ou 250 pixels du centre du
spectre, qui en fait 512 de rayon. Cela équivaut à une ouverture numérique de coupure de 0,55 ou de
0,92 (r × λ / (1024 × 0,175 µm)). TENEGRAD est pris à son K unique du banc de densité (14,99,
`report_choix_focus_seuil`). Comme les hologrammes sont les mêmes, la comparaison se fait paire par
paire : « gagnées / perdues » compte les paires résolues avec la variante et pas avec la référence, et
l'inverse.

| réglage | d50 (µm) | d90 (µm) | résolues | fusion | > 2 | gagnées / perdues | hors boite |
|---|---:|---:|---:|---:|---:|---:|---:|
| **référence** (SoV, K = 25, passe-haut 15) | 6,2 | 15,5 | 149 | 64 | 72 | | 0 |
| passe-bas 150 (ON 0,55) | 8,2 | 18,5 | 110 | 100 | 79 | 23 / 62 | 27 |
| passe-bas 250 (ON 0,92) | 6,9 | 18,0 | 127 | 80 | 81 | 7 / 29 | 3 |
| **TENEGRAD**, K = 14,99 | **5,5** | **6,9** | **175** | 66 | 49 | **31 / 5** | 0 |

- **Le passe-bas dégrade la séparation.** Il élargit la réponse de chaque bactérie, ce qui fait plus de
  fusions, et il ajoute des fausses détections hors de la paire : 27 à 150 pixels. L'effet est d'autant
  plus fort que la coupure est basse.
- **TENEGRAD sépare mieux les paires.** Il gagne 31 paires et n'en perd que 5, ce qui est peu probable
  par hasard (test des signes, p ≈ 10⁻⁵). Il donne surtout moins de paires à plus de deux détections
  (49 contre 72). C'est le seul réglage dont le d90 est mesurable : à partir de 7 µm, le taux reste
  entre 0,90 et 1. Les paires quasi axiales restent les plus dures : 0,5 à 0,7 résolues entre 7 et
  14 µm.
- **C'est cohérent avec le banc des critères de focus** (`report_choix_focus_seuil/RAPPORT.md`,
  section 4) : sur l'ancien jeu, TENEGRAD séparait déjà mieux les paires que SoV (d50 des paires
  aléatoires 6,1 contre 7,25 µm). En revanche, il perdait en forte densité (F1 0,887 contre 0,946 à
  N = 500) : son K dérive avec la densité. Le choix de SoV pour le GUI tient donc toujours. TENEGRAD est
  à considérer pour un échantillon peu dense où les bactéries se rapprochent.

Fichiers : `resultats_aleatoires_K25_pb150/`, `resultats_aleatoires_K25_pb250/`,
`resultats_aleatoires_K14.99_TENEGRAD/`, et les journaux `journal_aleatoires_passebas150.txt`,
`journal_aleatoires_passebas250.txt`, `journal_aleatoires_focusTENEGRADK14.99.txt`.
