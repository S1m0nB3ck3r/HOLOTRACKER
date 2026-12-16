# Dynamique des bactéries des films de référence — 2026-12-11

Films réels : `Film REF/bacteria` (100 images) et `Film REF 2` (3000 images), 1024 × 1024, 0,175 µm/pixel.
Unités : **µm et images** (la cadence n'est pas connue). Z = distance au capteur.

## 1. Chaîne

| Étape | Script | Réglages |
|---|---|---|
| Locate | `localiser_film.py` (lance tel quel `code_locate/script_localisation_pipeline_local_MAD_CCL.py`, seuls le dossier du film et le CSV de sortie changent) | seuil local MAD K = 25, CCL, SUM_OF_VARIANCE, sum_size 9, 240 plans de 0,5 µm, passe-haut 15 |
| Link | `dynamique_bacteries.py` → `code_link/processor.py` (trackpy 0.6.2) | rayon 5 µm par axe, mémoire 3, longueur ≥ 20 images (l'application en garde 50 : trop court pour les nageuses) |
| Fantômes | `dynamique_bacteries.py` | paires de trajectoires à < 1 µm en XY et 4–7,5 µm en Z, décalage stable (écart-type < 1 µm) sur ≥ 10 images : la moins volumineuse est retirée |
| Lissage | `dynamique_bacteries.py` | régression locale du second degré sur ± 3 images → position et vitesse |
| Analyse | `dynamique_bacteries.py` | MSD = v²τ² + 2dDτ + 2dσ² (τ = 1–10) ; nageuse si v·10 > 2√(2(2D_xy + D_z)·10) ; persistance, rotation azimutale, virages, voisines |
| Fenêtres | `choisir_fenetres.py` | fenêtres de 100 images de Film REF 2 à rejouer (section 5) |
| Parois | `inclinaison_parois.py` | inclinaison du déplacement des nageuses selon la distance aux parois (section 3) |

`python report_bacteria_dynamics/dynamique_bacteries.py <localisations.csv> <dossier de sortie>`

**Link sur Film REF 2** : avec 5 µm, trackpy refuse le film (« particle has 12 forward candidates » : son lieur
numba n'accepte pas plus de 9 candidates par point). `dynamique_bacteries.py` passe alors au repli documenté de
trackpy, `adaptive_stop` = 1 µm : le rayon n'est réduit (× 0,95 par pas) que dans les sous-réseaux trop chargés.
Il n'agit qu'en cas d'échec (Film REF inchangé) et est noté dans `modele_dynamique.json`
(`link.rayon_adaptatif_jusqu_a_um`). **L'application HoloTracker Link échouera de la même façon sur Film REF 2
avec 5 µm** (`processor.py` n'est pas modifié).

## 2. Constats sur la détection

- **Fantômes axiaux** : Locate re-détecte une même bactérie ≈ 5,5 µm plus loin en Z (second maximum axial du
  focus). Film REF : 22 trajectoires fantômes sur 163 ; Film REF 2 : 464 sur 2689. C'est le pic à 4,5–6,5 µm de la
  distance à la plus proche voisine (Film REF : 3828 paires, dXY 0,33 µm, |dZ| 5,49 µm).
- **Fragmentation** : paires à moins de 3 µm (Film REF : 3482, dXY 0,8 µm, dZ 0,64 µm).
- **Détections non liées** : Film REF, 154 détections par image (médiane) pour 84 points de trajectoires.
- **Agitation en Z** : D_z des non-nageuses (0,023 ; 0,033 µm²/image) dépasse D_xy (0,010 ; 0,006), ce qu'une
  diffusion passive ne fait pas ; bruit de localisation σ_z 0,34–0,37 µm contre σ_xy 0,06–0,11 µm. Après
  lissage, des non-nageuses font encore des sauts de plus de 1 µm par image en Z (section 5).
- **Z ≈ 0** : des trajectoires collées au capteur (Film REF 2 : 317 de Z médian < 2 µm, ≈ 4 points par image) ;
  objets collés à la vitre ou artefacts, non tranché.
- Film REF 2 : les détections montent de 83 à 124 par image sur les 900 premières images, puis restent stables.

## 3. Dynamique

| | Film REF | Film REF 2 |
|---|---|---|
| Images | 100 | 3000 |
| Détections par image (médiane) | 154 | 119 |
| Points de trajectoires par image | 84 | 76 |
| Trajectoires (fantômes retirés) | 141 | 2225 |
| Nageuses (trajectoires / points) | 45 % / **42 %** | 21 % / **16 %** |
| Nageuses à v > 0,4 µm/image (part des points) | 39 % | 11 % |
| Vitesse de nage (médiane, p10–p90) | 0,81 (0,48–1,09) | 0,80 (0,10–1,15) |
| idem, v > 0,4 µm/image | 0,84 | 0,98 |
| Inclinaison du déplacement sur Z (médiane ; part > 60°) | 73° ; 73 % | 63° ; 53 % |
| idem, v > 0,4 µm/image | 72° ; 75 % | 69° ; 70 % |
| D_r (persistance, rad²/image) | 0,0055 | 0,0081 |
| Rotation azimutale \|ω\| (médiane ; p90) | 0,50 ; 2,7 °/image | 0,70 ; 3,5 °/image |
| D_θ (médiane) | 0,0012 | 0,0017 rad²/image |
| Virage sur 5 images (médiane ; p90) | 12° ; 37° | 14° ; **111°** |
| Non-nageuses D_xy / D_z (µm²/image) | 0,010 / 0,023 | 0,0064 / 0,033 |
| Z des trajectoires (médiane ; p5–p95) | **69** ; 6,5–104 µm | **40** ; 1,8–106 µm |
| Plus proche voisine (médiane) | 5,9 µm | 6,2 µm |

**Inclinaison** = angle entre la direction de **déplacement** (vitesse) et l'axe Z, atan2(v_xy, v_z) ; ce n'est pas
l'orientation du corps, que HOLOTRACKER ne mesure pas.

**La nage individuelle est la même** : ≈ 0,8–1 µm/image, surtout horizontale, azimut qui tourne lentement
(boucles), inclinaison stable le long d'une trajectoire (Film REF : écart quadratique de φ 15° à τ = 10 contre 19°
attendus pour un D_r isotrope ; l'azimut tourne de 59°).
**La population diffère** : Film REF 2 a 3 fois moins de nageuses et des bactéries plus basses (Z médian 40 µm
contre 69). Ce n'est pas une évolution pendant le film : par tranches de 300 images, nageuses 14–19 % des points
et Z médian 37–45 µm d'un bout à l'autre. C'est l'état de cet échantillon.
Film REF 2 a plus de changements brusques de direction (virage p90 111°) : 216 événements à plus de 90° chez les
nageuses (vitesse > 0,4 µm/image de part et d'autre, angle médian 136° : surtout des demi-tours), dont 99 isolés
(aucune autre détection à moins de 8 µm, donc pas un échange d'identité par Link). La vitesse ne s'effondre pas
pendant ces événements (minimum médian 0,52 µm/image sur ± 4 images), mais le lissage sur 7 images peut masquer
un arrêt bref.
Dérive commune : sur Film REF, les non-nageuses glissent ensemble de 0,046 µm/image selon X (léger écoulement ?) ;
0,009 sur Film REF 2.

### Inclinaison selon la hauteur — les nageuses longent les parois

Parois du capillaire (100 µm) repérées par l'accumulation des bactéries dans les deux films : z ≈ 3 et ≈ 107 µm
(104 µm d'écart). Points de nage à vitesse lissée > 0,4 µm/image, déplacement instantané :

| Distance à la paroi la plus proche | Inclinaison médiane (REF / REF 2) | Part > 60° | Part allant vers cette paroi |
|---|---|---|---|
| < 5 µm | **82° / 77°** | 89 % / 77 % | 43 % / 48 % |
| 5–10 µm | 71° / 66° | 75 % / 61 % | 44 % / 47 % |
| 10–20 µm | 64° / 68° | 58 % / 66 % | 49 % / 47 % |
| 20–35 µm | 54° / 63° | 42 % / 55 % | 56 % / 48 % |
| 35–60 µm (milieu) | **63° / 63°** | 54 % / 54 % | 55 % / 49 % |

Directions isotropes : médiane 60°, 50 % au-dessus de 60°. 63 nageuses (REF), 456 (REF 2).
- **Pas de nage nette vers la paroi la plus proche** : ≈ 50 % des déplacements vont vers elle à toutes les hauteurs ;
  composante moyenne vers la paroi ± 0,03 de la vitesse (REF 2, 24 000 points).
- **Près des parois (< 5–10 µm), les nageuses se déplacent parallèlement à elles** (piégeage hydrodynamique) et
  s'y accumulent ; **au milieu, directions quasi isotropes**. Les 73 % au-dessus de 60° du bilan global viennent
  surtout des nageuses près des parois.
- Réserves : 10 à 30 trajectoires par tranche pour Film REF ; points d'une même trajectoire corrélés ; le bruit en Z
  grossit |v_z| (inclinaison sous-estimée d'environ 7° d'après le film simulé).

## 4. Films simulés à densité choisie (`FILM_REF_SIMULATED/film_REF*`, supprimés le 2026-12-11)

Ces films ont été supprimés à la demande de Simon (morceaux pris parmi des trajectoires qui comprenaient fantômes et
fragments, bactéries qui disparaissaient en plein champ) ; le générateur est conservé. Ce qui suit décrit le modèle
et sa validation.

Générateur `Simu-Bacteria-Holograms/SIMU_FILM_REF/generate_film_ref_simulated.py`, **modèle empirique** (refait le
2026-12-11 ; il remplace un modèle paramétrique qui ne reproduisait ni l'effet des parois, ni les demi-tours, et
reprenait les biais de l'estimateur) :
- chaque bactérie suit un morceau de trajectoire réelle (trajectoires lissées de `resultats_film_REF` ou
  `resultats_film_REF_2`), **déplacé en X, Y, tourné autour de Z et décalé dans le temps ; Z inchangé** ;
- N bactéries à chaque image : une trajectoire qui finit est remplacée par une autre, depuis son début ; bords X, Y
  périodiques (nouvelle identité) ;
- dérive commune du film retirée (≈ 0,05 µm/image selon X dans Film REF) ;
- non-nageuses : X, Y, Z relissés sur ± 10 images (mouvement lent réel), plus un brownien synthétique pour
  l'agitation rapide (coefficient 1,6 × D_xy mesuré, calibré pour que l'analyse de la vérité terrain redonne le
  D_xy mesuré : 0,0089–0,0098 pour 0,0100 sur Film REF, 0,0065–0,0067 pour 0,0064 sur Film REF 2) ;
- bâtonnet des nageuses aligné sur leur vitesse (hypothèse), orientation diffusive des non-nageuses (estimée).

Films : `film_REF_N84_1`, `_2` et `film_REF2_N76_1`, `_2` (trajectoires et densité de chaque film réel) ;
`film_REF_N100` … `film_REF_N500` (trajectoires de Film REF, 100 à 500 bactéries ; de N300 à N500, chacune des 141
trajectoires réelles sert plusieurs fois).

**Vérification de bout en bout** sur `film_REF_N84_1`, tirage sans chevauchement du 2026-12-11 (`resultats_film_REF_N84_1_verite` : vérité terrain analysée ;
`resultats_film_REF_N84_1_locate` : Locate + Link + analyse sur les BMP simulés) :

| | Film REF | Vérité | Locate |
|---|---|---|---|
| Détections / points liés par image | 154 / 84 | 84 / 82 | 95 / 86 |
| Fantômes retirés | 22 | 0 | 0 |
| Nageuses (part des points) | 0,42 | 0,47 | 0,44 |
| Vitesse de nage (médiane ; p90) | 0,81 ; 1,09 | 0,78 ; 1,12 | 0,78 ; 1,12 |
| Inclinaison (médiane ; > 60°) | 73° ; 0,73 | 73° ; 0,68 | 76° ; 0,66 |
| D_r | 0,0055 | 0,0042 | 0,0043 |
| \|ω\| (médiane ; p90) | 0,50 ; 2,7 | 0,49 ; 2,0 | 0,54 ; 2,1 |
| Virage sur 5 images (médiane ; p90) | 12° ; 37° | 11° ; 29° | 11° ; 32° |
| D_xy / D_z non-nageuses | 0,010 / 0,023 | 0,0093 / 0,0120 | 0,0102 / 0,0129 |
| σ_xy / σ_z | 0,06 / 0,34 | 0,06 / 0,10 | 0,07 / 0,17 |
| Z des trajectoires (p5 ; médiane ; p95) | 6,5 ; 69 ; 104 | 10,6 ; 67 ; 104 | 10,4 ; 67 ; 104 |
| Plus proche voisine | 5,9 µm | 20 µm | 19 µm |

Selon le tirage, les grandeurs des nageuses varient autour de celles du réel : sur le tirage précédent du même
film (avant l'interdiction des chevauchements, qui n'a refusé qu'un placement ici), D_r 0,0049 et virage p90 40°
(vérité), contre 0,0042 et 29° maintenant. Un film de 84 bactéries ne contient qu'une partie des 64 nageuses
réelles (ici 114 des 141 trajectoires).

Inclinaison selon la distance à la paroi la plus proche (`inclinaison_parois.py`), médiane :

| Distance | Film REF | Vérité | Locate |
|---|---|---|---|
| < 5 µm | 82° | 82° | 82° |
| 5–10 µm | 71° | 71° | 73° |
| 10–20 µm | 64° | 66° | 66° |
| 20–35 µm | 54° | 52° | 51° |
| 35–60 µm | 63° | 69° | 68° |

- **La nage, les virages, la distribution en Z et l'effet des parois sont reproduits**, et Locate + Link les
  retrouvent.
- **Diffusion des non-nageuses** : D_xy reproduit ; D_z ≈ D_xy (diffusion isotrope), le D_z réel plus grand venant
  du bruit de localisation en Z.
- **Ce que la simulation ne produit pas** : les fantômes axiaux, les fragments et les détections non liées du réel
  (95 détections par image pour 84 bactéries, contre 154 ; plus proche voisine 19 µm contre 5,9), et le bruit de
  localisation en Z du réel (0,17 contre 0,34 µm). Origine non identifiée.
- **Pas de chevauchement** (2026-12-11) : la première version n'empêchait pas deux bâtonnets de se recouvrir (de
  N300 à N500, 0,1 à 0,2 paire par image ; le masque garde le maximum par voxel, une paire qui se recouvre devenait
  un seul objet). Désormais chaque placement (rotation + décalage d'un morceau) est vérifié sur toutes les images
  où il est affiché ; s'il passe à moins de 0,2 µm (écart entre surfaces) d'un bâtonnet déjà placé, il est refusé
  et retiré. Les trajectoires ne sont pas modifiées. 0 à 20 placements refusés par film ; écart minimal 0,22 à
  2,6 µm selon le film. Paires proches par film : `FILM_REF_SIMULATED/README.md`, section « Bactéries proches ».
- **Défaut connu, non corrigé** : les morceaux sont pris parmi toutes les trajectoires d'au moins 20 images,
  fantômes résiduels et fragments compris (voir section 5, filtrage) ; quand un morceau finit, sa bactérie disparaît
  en plein champ et une autre apparaît ailleurs : ≈ 1,3 fois par image à N84, 4,7 à N300 (trajectoires simulées de
  27 images en médiane).
- Limites du modèle : rien de nouveau hors des deux films (pas de paramètre réglable) ; trajectoires réutilisées
  aux fortes densités ; pas d'interactions ni d'effet de la densité sur la nage.

## 5. Films qui rejouent les trajectoires réelles (`FILM_REF_SIMULATED/replay_*`)

Générateur `Simu-Bacteria-Holograms/SIMU_FILM_REF/generate_film_ref_replay.py` : les trajectoires réelles, nageuses et
non-nageuses, aux mêmes positions et aux mêmes images, trous de Link comblés par interpolation linéaire ; bâtonnet
aligné sur la vitesse lissée des nageuses (> 0,3 µm/image, sinon orientation gardée), orientation diffusive pour les
non-nageuses ; Z ≥ 0,5 µm.
- Nageuses : trajectoires légèrement lissées (second degré sur ± 3 images).
- Non-nageuses (2026-12-11, à la demande de Simon) : positions de Link **sans lissage** ni brownien synthétique ;
  elles gardent le bruit de localisation (en Z, saut médian 0,14–0,16 µm d'une image à l'autre, 46 à 98 sauts de plus
  de 1 µm par film). Avant : X, Y, Z relissés sur ± 10 images plus un brownien synthétique calibré.
- Filtrage : fantômes et trajectoires de moins de 100 images retirés (voir plus bas).

Fenêtres de Film REF 2 (`choisir_fenetres.py`, note = part liée − part de fantômes − variation du nombre de
détections + nageuses présentes ≥ 60 images + changements de direction isolés, fenêtres sans recouvrement) :

| Film | Images réelles | Détections/img | Liées/img | Fantômes | Nageuses ≥ 60 img | Changements de direction isolés | Trajectoires (nageuses) | Bactéries/img |
|---|---|---|---|---|---|---|---|---|
| `replay_film_REF` (supprimé) | 1–100 | 154 | 84 | – | – | – | 141 (64) | 88 |
| `replay_film_REF_2_0011` | 11–110 | 89 | 59 | 3,2 % | 5 | 5 | 117 (24) | 64 |
| `replay_film_REF_2_1621` | 1621–1720 | 135 | 84 | 7,0 % | 14 | 7 | 187 (39) | 91 |
| `replay_film_REF_2_2591` | 2591–2690 | 125 | 79 | 6,2 % | 12 | 8 | 155 (33) | 83 |
| *médiane des fenêtres de Film REF 2* | | *121* | *75* | *5,6 %* | *7* | *3* | | |

Chevauchements : aux positions réelles, avec une taille et une orientation imposées (non mesurées), 0,26 % des
bactéries de `replay_film_REF` et 0,7 à 2,6 % de celles des fenêtres de Film REF 2 se recouvraient (première
version). Centres à 0,6–1,2 µm ; surtout des passages rapprochés de 3–4 images ; dans la fenêtre 11–110, 75 % des
paires près du capteur (z < 3 µm) ; quelques paires durables (jusqu'à 26 images), peut-être deux détections d'une
même bactérie. Désormais les bâtonnets sont écartés jusqu'à 0,2 µm entre surfaces (`separer_en_rampe`) :
déplacement minimal image par image, étalé en rampe sur ± 5 images, puis 4 passes « lisser la correction dans le
temps, réécarter » (sans elles, des sauts jusqu'à 0,66 µm d'une image à l'autre là où deux trajectoires réelles se
croisent). Résultat : correction médiane 0,02–0,07 µm, au plus 0,36 à 0,74 µm, variation d'une image à l'autre au
plus 0,05 à 0,30 µm (un seul pas au-dessus de 0,2 µm sur les quatre films) ; colonne `SEPARATION (um)` de la vérité
terrain.

**Filtrage des trajectoires rejouées** (2026-12-11).

*Fantômes.* Le retrait de `dynamique_bacteries.py` (Δxy < 1 µm, 4 < Δz < 7,5 µm, ≥ 10 images ; le plus faible en voxels
est le fantôme) en laisse passer : parmi les paires de trajectoires presque superposées en XY (Δxy < 2 µm) de Film
REF, l'écart en Z s'accumule à 5–6 µm (154 paires-images) et à 8–10 µm (168), contre 9 à 15 aux petits écarts. Sur
les positions brutes de Link de tout le film, dans les paires empilées (Δxy < 2 µm, 3,5 < Δz < 11 µm pendant au moins
la moitié des images de la plus faible, et ≥ 5 images), la plus faible a 2 à 4 % des voxels de l'autre (médiane ; 95 %
sous 9 % sur Film REF, 13 % sur Film REF 2) et se trouve 4 à 11 µm plus loin du capteur dans 85–88 % des cas.
**Critère retenu** : une trajectoire est un fantôme si elle est ainsi empilée sur une autre et a moins de 0,25 fois
ses voxels (médiane). Deux objets empilés de taille comparable sont gardés (1 paire sur Film REF, 35 sur Film REF 2).
Une première version retirait la plus *courte* de la paire : ce n'était la plus faible que dans 34 paires sur 84 de
Film REF (elle retirait souvent la bactérie et gardait le fantôme).

*Trajectoires courtes* (demande de Simon) : ne sont gardées que les trajectoires d'au moins 100 images sur tout le
film réel, de la première à la dernière détection, trous de mémoire de Link compris (comblés par interpolation
linéaire). Une version intermédiaire ne gardait que les trajectoires présentes sur toute la fenêtre ou entrant /
sortant par un bord : deux tiers des trajectoires détectées commencent ou finissent en plein champ (détection perdue,
fragment). Allonger la mémoire de trackpy ne les reconnecte pas : sur Film REF, 52 trajectoires complètes (fantômes
retirés) avec une mémoire de 3 images, 57 avec 10, 56 avec 20 ; avec la prédiction par la vitesse de trackpy, 38 à 40.
**Seul Film REF 2 est simulé** : Film REF n'a que 100 images, il n'en resterait que les bactéries suivies du début à
la fin (`replay_film_REF` supprimé).

| Film | Gardées / détectées | Fantômes | Moins de 100 images | Nageuses | Bactéries/img | Apparitions / disparitions en plein champ restantes |
|---|---|---|---|---|---|---|
| `replay_film_REF_2_0011` | 41 / 117 | 10 | 66 | 4 | 38 | 8 / 0 |
| `replay_film_REF_2_1621` | 72 / 189 | 53 | 64 | 17 | 55 | 11 / 9 |
| `replay_film_REF_2_2591` | 69 / 158 | 41 | 48 | 11 | 59 | 15 / 5 |

(Trajectoires détectées : comptées sur les positions brutes des non-nageuses, dont l'étendue diffère un peu de celle
des trajectoires lissées : 189 et 158 au lieu de 187 et 155.)

Après filtrage, plus aucune paire n'a besoin d'être écartée (écart minimal entre surfaces 0,65 à 1,76 µm) et il ne reste
que 0,05 à 0,08 paire par image sous la résolution. Les paires proches des rejeux non filtrés venaient presque toutes
des fantômes et des fragments. Cela ne montre pas que les vraies bactéries s'évitent : des bactéries proches sont
justement celles que la détection fusionne ou perd, et dont les trajectoires coupées sont retirées.

La fenêtre 11–110 est au début du film, pendant la montée du nombre de détections : peu de bactéries, mais très
peu de fantômes et la meilleure part de détections liées.

Les nageuses gardent le bruit de localisation résiduel en Z (après lissage sur ± 3 images), faible devant leur
déplacement.

## 6. Fichiers

`resultats_<film>/` : `localisations_local_MAD_CCL.csv` (Locate), `TRAJECTORIES_link.csv` (Link, format de
l'application), `trajectoires_fantomes.csv`, `trajectoires_lissees.csv`, `par_trajectoire.csv`,
`modele_dynamique.json` (toutes les grandeurs ci-dessus, lues par le générateur), `dynamique.png`,
`trajectoires_diffusion.png`, `journal*.txt` ; pour Film REF 2, en plus : `fenetres.csv`,
`fenetres_choisies.json`, `evenements_direction.csv` ; `inclinaison_parois.csv` (écrit par
`inclinaison_parois.py`). Films simulés : `resultats_film_REF_N84_1_verite` (vérité terrain au format Locate,
`NUMBER OF VOXEL` = 100) et `resultats_film_REF_N84_1_locate`.

Effets de bord : le script Locate écrit aussi `Film REF/bacteria/result_local_MAD_CCL.csv` (pour Film REF) et
crée un dossier `mean/` (hologramme moyen) dans chaque film traité (`Film REF 2/mean/`,
`FILM_REF_SIMULATED/film_REF_N84_1/mean/`).

## 7. Statistiques de nage pour un générateur de trajectoires nouvelles (2026-12-16)

Objectif (demande de Simon) : tirer des films réels les statistiques dont un générateur aurait besoin pour
créer des trajectoires **nouvelles**, au lieu de rejouer ou de déplacer des trajectoires réelles. Unités : µm et
images.

**Données.** `extraire_trajectoires.py` écrit deux tables de même qualité :
- **replay** : la vérité terrain des trois films `SIMU REPLAY FILM REEL`. Ce sont 181 trajectoires, dont 32
  nageuses (2 443 points de nage).
- **film_REF_2** : les 3 000 images de Film REF 2, filtrées exactement comme le replay (fonctions `load_tracks`,
  `fantomes` et `filtrer` du générateur de replay). Ce sont 392 trajectoires, dont **88 nageuses** (19 653
  points de nage).

Dans les deux cas, les nageuses sont lissées (second degré sur ± 3 images) et les non-nageuses sont brutes.
`statistiques_dynamique.py <source>` en tire `statistiques/<source>/modele_statistique.json`, les tables par
trajectoire, `virages.csv` et `statistiques.png`.

| | replay | film_REF_2 |
|---|---:|---:|
| Nageuses (trajectoires ; points) | 18 % ; 16 % | 22 % ; 13 % |
| Bactéries par image (médiane) ; concentration | 54 ; 1,6 × 10⁷ /mL | 53 ; 1,6 × 10⁷ /mL |
| Z des nageuses (p5 ; médiane ; p95) | 10 ; 75 ; 107 µm | 9 ; 67 ; 107 µm |
| Z des non-nageuses (p5 ; médiane ; p95) | 3 ; 39 ; 102 µm | 3 ; 39 ; 96 µm |
| Vitesse par trajectoire (p10 ; médiane ; p90) | 0,58 ; 0,99 ; 1,20 | 0,63 ; 1,02 ; 1,21 µm/image |
| Fluctuation de vitesse le long d'une trajectoire (CV ; corrélation) | 0,22 ; 2 images | 0,24 ; 3 images |
| D_r (pente de la corrélation de direction, τ = 5–30) | 0,012 | 0,0084 rad²/image |
| Temps de persistance 1/(2 D_r) | 42 | 59 images |
| Angle tourné d'une image à l'autre (médiane ; p90) | 8,6° ; 22° | 7,9° ; 21° |
| Virages francs (> 90° en 5 images) : un toutes les | 77 | 69 images de nage |
| Angle des virages (p25 ; médiane ; p75) ; demi-tours > 150° | 138 ; 157 ; 170° ; 63 % | 125 ; 154 ; 170° ; 55 % |
| Vitesse minimale pendant un virage / vitesse avant | 0,30 | 0,26 |
| Rectitude (ligne droite / chemin) sur 10 ; 25 ; 50 images | 0,98 ; 0,96 ; 0,78 | 0,98 ; 0,97 ; 0,94 |
| Élévation du déplacement, < 5 µm d'une paroi | 11° | 12° |
| idem, 35–60 µm (milieu) | 18° | 29° |
| Ondulation (au-delà du bruit, perpendiculaire à la nage) | – | 0,05 µm RMS |
| Non-nageuses D_xy ; D_z (médianes) | 0,0061 ; 0,011 | 0,0069 ; 0,021 µm²/image |
| Non-nageuses σ_xy ; σ_z (bruit de localisation) | 0,03 ; 0,18 | 0,06 ; 0,24 µm |
| Kurtosis des pas en Z des non-nageuses | 80 | 21 |

**Lecture.**
- **Nage de type « course et demi-tour » (run-reverse).** Une nageuse va presque droit, à ~1 µm/image. Sa
  direction se décorrèle lentement : la persistance est de 40 à 60 images. Toutes les ~70 images, elle fait un
  virage franc, le plus souvent un demi-tour (pic vers 170°), en ralentissant fortement (vitesse divisée par
  3 à 4). Il reste un fond de virages entre 90° et 150°.
- **Ondulation négligeable** : 0,05 µm RMS au-delà du bruit, sous la taille d'un voxel (0,175 µm). Elle n'est
  pas à modéliser. Elle n'est mesurée que pour une période de moins de ~7 images, celle que le lissage efface.
- **Les parois** : à moins de 5 µm d'une paroi, la nage est presque horizontale (élévation médiane 12°). Au
  milieu, elle est proche de l'isotrope (médiane 29°, contre 30° pour des directions isotropes en 3D).
- **Les non-nageuses diffusent lentement** (D_xy ≈ 0,007 µm²/image). Leur D_z plus grand et leurs sauts en Z
  (kurtosis 20 à 80) viennent du bruit de localisation en Z, pas d'un mouvement : une vérité terrain
  simulée doit leur donner une diffusion isotrope (D_z = D_xy) et laisser Locate ajouter son propre bruit.
- **Les deux classes ne sont pas à la même hauteur** : les nageuses sont plutôt dans la moitié haute (Z médian
  67–75 µm), les non-nageuses dans la moitié basse (39 µm), avec une accumulation contre la paroi du bas.
- **Un petit groupe de « nageuses » lentes** (vitesse < 0,4 µm/image, une dizaine de trajectoires) se détache
  de la population principale (0,8–1,3 µm/image). Ce sont peut-être des non-nageuses qui dérivent, classées
  nageuses par le critère MSD.
- **Les deux sources concordent**. film_REF_2 est 8 fois plus fourni : c'est lui qu'un générateur devrait
  utiliser. Le replay n'a que 27 virages.

Limites :
- les nageuses lissées sous-estiment les détails rapides (moins de ~7 images) ;
- 88 nageuses seulement, et leurs points sont corrélés le long d'une trajectoire : l'histogramme de Z des
  nageuses est dominé par quelques longues trajectoires ;
- la cadence n'est pas connue, d'où des vitesses en µm/image.

## 8. Générateur de trajectoires nouvelles et films `SIMU FILM STATISTIQUE` (2026-12-16)

Générateur : `Simu-Bacteria-Holograms/SIMU_FILM_REF/generate_film_statistique.py`. Il lit les
statistiques de la section 7 (`statistiques/film_REF_2/`) et tire des trajectoires nouvelles. Aucune
trajectoire réelle n'est rejouée. Films : `HOLOGRAM_DATA/SIMULATION/SIMU FILM STATISTIQUE/SIMU_STAT_N050`,
`N100`, `N200` (52, 95 et 199 bactéries par image ; 100 images ; distance volume-caméra 30 µm).

**Modèle** (µm et images ; boîte périodique en XY débordant le champ de 10 µm ; parois en z = 3 et 107 µm) :
- 13 % de nageuses (part des points du film réel) ;
- nageuse : vitesse propre tirée parmi les vitesses des trajectoires réelles (sans les lentes, < 0,4 µm/image),
  fluctuation AR(1) de CV 0,22 et de temps de corrélation 3 images ; diffusion de rotation entre les virages ;
  virages par **épisodes** (voir ci-dessous), angle et ralentissement tirés parmi les virages réels, durée
  3 images ; à moins de 5 µm d'une paroi, la composante verticale de la direction perd 3 % par image ;
  réflexion sur les parois ; bâtonnet aligné sur la nage ;
- non-nageuse : brownien isotrope, D tiré parmi les D_xy réels (quantiles 5–95 %) ; le D_z réel, trois fois plus
  grand, est du bruit de localisation et n'est pas repris ;
- Z de départ tiré par classe dans la distribution réelle ; collisions par `film_common.separer` (0,2 µm entre
  surfaces) ; une bactérie qui sort de la boîte rentre de l'autre côté sous un nouveau numéro.

**Les virages vont par salves.** Une loi de Poisson à la fréquence mesurée (1 virage / 69 images) décorrélait la
direction deux fois trop vite (D_r 0,019 au lieu de 0,0084), même sans diffusion de rotation. Dans le film réel,
l'intervalle médian entre deux virages d'une même nageuse est de 14 images, 56 % font moins de 20 images, et
deux demi-tours rapprochés ramènent la nageuse dans sa direction : la persistance à long terme en souffre peu.
D'où les épisodes : un épisode commence selon une loi de Poisson ; après chaque virage, un autre suit avec la
probabilité mesurée (part des virages suivis d'un autre à moins de 20 images), après un intervalle tiré parmi
les intervalles réels de moins de 20 images.

**Calage** (vérité terrain de 1000 images à N = 200, nageuses lissées comme les réelles, même analyse que le
film réel ; `statistiques/SIMU_STAT_N200_1000_IMAGES/`). Trois réglages non mesurés directement : CV 0,22,
diffusion de rotation 0,0015 rad²/image, alignement aux parois 3 %/image.

| Grandeur | Film REF 2 | Généré (1000 images) |
|---|---|---|
| Vitesse par trajectoire p10 / p50 / p90 (µm/image) | 0,63 / 1,02 / 1,21 | 0,73 / 0,96 / 1,13 |
| CV de la vitesse le long d'une trajectoire | 0,235 | 0,227 |
| D_r (τ = 5–30) ; persistance | 0,0084 ; 59 images | 0,0095 ; 52 images |
| Virages : 1 toutes les … images de nage | 69 | 67 |
| Angle de virage p25 / p50 / p75 ; demi-tours > 150° | 125 / 154 / 170° ; 55 % | 124 / 148 / 167° ; 47 % |
| Vitesse min / vitesse avant pendant un virage | 0,26 | 0,24 |
| Rectitude 10 / 25 / 50 images | 0,98 / 0,97 / 0,94 | 1,00 / 0,99 / 0,94 |
| Élévation, 0–5 / 5–10 / 10–20 / 20–35 / 35–60 µm d'une paroi | 12 / 25 / 24 / 28 / 29° | 15 / 24 / 23 / 23 / 31° |
| Non-nageuses D_xy ; D_z (µm²/image) | 0,0069 ; 0,021 | 0,0071 ; 0,0072 |
| Angle tourné d'une image à l'autre, médiane | 7,9° | 2,2° |

- Avec une diffusion de rotation de 0,001 au lieu de 0,0015, D_r tombe à 0,0088 mais la rectitude sur 50 images
  monte à 0,964 : on a gardé 0,0015, qui encadre les deux.
- L'angle tourné d'une image à l'autre est 3 fois plus petit que dans le réel : celui du réel contient le bruit
  de localisation qui reste après le lissage (amplitude A = 0,935 de la corrélation de direction). La vérité
  terrain n'en a pas ; Locate ajoutera le sien.
- Sur les films de 100 images, les statistiques des nageuses (14 à 32 nageuses, trajectoires courtes) sont
  bruitées : D_r mesuré 0,006 à 0,017, comme le replay (0,012 sur ses fenêtres de 100 images, contre 0,0084 sur
  le film entier). Le calage se juge sur 1000 images.

**Distance volume-caméra 30 µm.** Les films ont d'abord été rendus avec la géométrie de Film REF 2 (paroi du bas
à 3 µm du capteur). Locate (CLI, seuil local MAD K 25, SUM_OF_VARIANCE) y faisait beaucoup de fausses détections
de quelques voxels entre le capteur et les bactéries proches de la paroi du bas : précision 0,79 à N = 50 (2/3
des fausses détections à z < 4 µm), et Link (trackpy) refusait un amas de 10 détections à moins de 5 µm. Rendus
à 30 µm du capteur (même dynamique, même graine), avec Locate à partir de 30 µm :

| N | Rappel | Précision | Erreur médiane \|dx\|, \|dy\|, \|dz\| (µm) | Trajectoires vraies ≥ 20 images retrouvées | Trajectoires Link pures à ≥ 95 % |
|---|---|---|---|---|---|
| 50 (paroi à 3 µm) | 0,99 | 0,79 | 0,05 / 0,05 / 0,14 | 100 % (après filtre ≥ 20 voxels) | 95 % |
| 50 (30 µm) | 0,98 | 0,90 | 0,05 / 0,05 / 0,13 | 100 % | 92 % |
| 200 (paroi à 3 µm) | 0,96 | 0,89 | 0,04 / 0,04 / 0,16 | 97 % (après filtre ≥ 20 voxels) | 94 % |
| 200 (30 µm) | 0,95 | 0,94 | 0,04 / 0,04 / 0,15 | 98 % | 93 % |

(Appariement de cette vérification rapide : 2 µm en XY, 5 µm en Z, assignation hongroise, tout le champ.)
Le reste des fausses détections, ~70–80 % à moins de 2 µm en XY d'une vraie bactérie, sont des re-détections
axiales (à ± 5 µm en Z). Recherche des meilleurs réglages de localisation sur ces films :
`report_meilleurs_reglages/`.
