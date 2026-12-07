# Validation du simulateur BPM par la théorie de Lorenz-Mie

Scripts : `mie_hologramme.py` (Mie exact, avec ses vérifications), `generer_bpm_sphere_unique.py` (BPM par le
simulateur de Simu-Bacteria-Holograms lui-même), `comparaison_bpm_mie.py`. Exécuté le 2026-12-04.
Journal : `resultats/journal_execution.txt`.

## Protocole

- Une **sphère unique** de polystyrène : diamètre 1,9 µm, n = 1,58, dans l'eau (n = 1,33), à λ = 660 nm.
  Pixel objet de 0,175 µm (caméra de 7 µm, ×40), grille de 1024², zero padding de 512 px dans la BPM, sans
  bruit.
- Distances entre la sphère et le plan de l'hologramme : 10, 20, 40, 60 et 80 µm.
- C'est la seule configuration où les deux calculs doivent coïncider : avec plusieurs sphères, la somme des
  champs de Mie ignore la diffusion multiple.
- Code de Mie vérifié :
  - théorème optique Q_ext = Q_sca, à la précision machine (Q_ext = 3,571, x = 12,0, 24 termes) ;
  - limite de Rayleigh, à 10⁻⁷ près ;
  - champ lointain, qui tend vers S(0), à 6 × 10⁻⁴ près.

  La version vectorielle et la version scalaire de l'hologramme diffèrent de moins de 0,003. La BPM du
  simulateur, qui est scalaire, n'y perd donc rien.

## Figures

**Synthèse** (`resultats/synthese.png`) : (a) accord des franges, (b) contraste maximal, (c) erreur de
localisation de HOLOTRACKER, selon la distance entre la sphère et l'hologramme.

![Synthèse BPM contre Lorenz-Mie](resultats/synthese.png)

**Profils radiaux des franges**, BPM et Mie, aux cinq distances (`resultats/profils_radiaux.png`) :

![Profils radiaux](resultats/profils_radiaux.png)

**Hologrammes à 20 µm** : BPM, Mie et leur différence (`resultats/hologrammes_z20.png`) :

![Hologrammes à 20 µm](resultats/hologrammes_z20.png)

## Résultats

### Franges (contraste I − 1, dans un disque de 40 µm)

| zc (µm) | corrélation BPM–Mie | écart quadratique relatif | contraste max BPM | contraste max Mie |
|---:|---:|---:|---:|---:|
| 10 | 0,922 | 0,39 | 0,96 | 0,93 |
| 20 | 0,961 | 0,29 | 0,72 | 0,67 |
| 40 | 0,974 | 0,24 | 0,45 | 0,41 |
| 60 | 0,981 | 0,22 | 0,33 | 0,29 |
| 80 | 0,981 | 0,22 | 0,26 | 0,23 |

- **La géométrie des franges est juste :** les anneaux tombent aux mêmes rayons (`profils_radiaux.png`).
- **L'amplitude est surestimée d'environ 10 %** par la BPM, et l'écart quadratique reste de 22 à 39 %. Il
  diminue quand la sphère s'éloigne de l'hologramme. Les anneaux d'ordre élevé (grands angles de diffusion)
  se déphasent légèrement, comme on l'attend de la BPM, qui traite mal la diffusion à grand angle.

### Position trouvée par HOLOTRACKER Locate

Réglages : passe-haut 15, SUM_OF_VARIANCE, sum_size 11 (1,9 µm, la taille de la sphère), local MAD K = 25.
Erreur = position trouvée − centre vrai.

| zc (µm) | ez BPM (µm) | ez Mie (µm) | écart BPM − Mie (µm) | ex, ey (µm), les deux |
|---:|---:|---:|---:|---:|
| 10 | −3,66 | −4,18 | +0,52 | ≤ 0,02 |
| 20 | −7,15 | −1,55 | −5,60 | ≤ 0,02 |
| 40 | −0,57 | −1,34 | +0,77 | ≤ 0,01 |
| 60 | −0,97 | −1,82 | +0,84 | ≤ 0,01 |
| 80 | −1,07 | −1,45 | +0,38 | ≤ 0,01 |

Le bruit capteur (0,015) ne change rien : moins de 0,01 µm d'écart.

- **En latéral, BPM et Mie donnent la même position**, exacte à 0,02 µm près.
- **En axial, même l'hologramme exact (Mie) place la sphère 1,3 à 4,2 µm trop près de la caméra.** Ce biais
  est physique, pas numérique. Une bille de polystyrène dans l'eau se comporte comme une lentille boule :
  sa focale, m·a / (2(m − 1)) avec m = 1,188, vaut environ 3 µm depuis le centre. Le critère de focus répond
  à ce point focal autant qu'à la sphère. Cheong, Krishnatreya et Grier (2010) décrivent un décalage
  d'environ 1,9 µm du maximum d'intensité pour des sphères plus grandes que λ.
- **Écarts BPM − Mie de 0,4 à 5,6 µm.** La carte de validité ci-dessous montre qu'ils viennent surtout de la
  segmentation, et non de la BPM. Avec une sphère unique sans bruit, le seuil local MAD devient très bas. La
  composante 3D se soude alors plus ou moins aux franges très contrastées près du plan de l'hologramme, et
  le barycentre est tiré de plusieurs micromètres. Mesuré par le pic du critère de focus, l'écart BPM − Mie
  pour cette bille tombe à 0,006–0,009 µm.

## Carte de validité de la BPM (sphère unique, indice et diamètre balayés)

Script : `carte_validite_bpm.py`. Résultats : `carte_validite/` (`carte_validite.csv`, `carte_validite.png`).

![Carte de validité](carte_validite/carte_validite.png)

Protocole :
- indices 1,354 (bactérie), 1,40, 1,45, 1,50 et 1,58 (polystyrène) ;
- diamètres 0,8, 1,5 et 1,9 µm ;
- distances zc de 20 et 40 µm ;
- `sum_size` égal à la taille de l'objet sur l'image : 5, 9 et 11 px.

Le régime de diffusion se résume au déphasage à travers la sphère, Δφ = 2π(n − n_m)d/λ :
- 0,16 à 0,37 rad pour une bactérie (bande verte sur la figure) ;
- 4,5 rad pour la bille de polystyrène (tirets).

Mesure de position : le **pic du critère de focus** autour de la sphère, c'est-à-dire son maximum puis un
barycentre dans une fenêtre de ±1 µm × ±2 µm (`comparaison_bpm_mie.pic_focus`). Cette mesure ne dépend ni du
seuil ni de la segmentation. La position du pipeline complet est aussi dans le CSV (colonnes `ez_*`), mais à
zc = 20 µm elle est faussée par la soudure décrite plus haut. Le premier passage, avec cette mesure seule,
est conservé dans `carte_validite_seuil_CCL_v1.csv`.

Résultats :

| régime | Δφ (rad) | corrélation des franges | contraste BPM / Mie | pic − centre vrai (Mie) | écart BPM − Mie du pic |
|---|---:|---:|---:|---:|---:|
| **bactérie : n = 1,354, d = 0,8 µm** | 0,18 | 0,986–0,990 | 0,96 | −0,03 à −0,07 µm | **≤ 0,01 µm** |
| **bactérie : n = 1,354, d = 1,5 µm** | 0,34 | **0,994–0,997** | 1,04 | −0,46 à −0,57 µm | **0,03 µm** |
| n = 1,40 à 1,50, d = 1,5 µm | 1,0–2,4 | 0,989–0,996 | 0,99–1,03 | −0,9 à −1,4 µm | 0,08 à 0,33 µm |
| d = 0,8 µm, tous indices | 0,2–1,9 | 0,967–0,990 | 0,88–0,96 | −0,03 à −0,23 µm | 0,01 à 0,09 µm |
| **bille : n = 1,58, d = 1,9 µm** | 4,5 | 0,961–0,974 | 1,07–1,09 | −2,3 à −2,4 µm | **≤ 0,01 µm** |

- **Dans le régime des bactéries, la BPM reproduit Mie.** La corrélation des franges est de 0,986 à 0,997, le
  contraste est juste à 4 % près, et le pic du critère tombe au même endroit à 0,03 µm près. C'est la
  validation directe du simulateur pour l'article.
- **Pour la bille de polystyrène**, l'amplitude des franges est trop forte de 7 à 9 %, mais le pic du critère
  tombe au même endroit (≤ 0,01 µm). La BPM suffit donc aussi pour localiser les billes.
- **Les petites sphères (0,8 µm) ont un contraste sous-estimé de 4 à 12 %**, quel que soit l'indice. C'est un
  effet de discrétisation : 1 à 2 tranches de 0,5 µm et 4 à 5 pixels. Leur position reste juste
  (≤ 0,09 µm).
- **Il y a quelques écarts isolés de 0,3 à 1,2 µm** (n = 1,354 et d = 1,9 µm à 20 µm, n = 1,40 et d = 1,9 µm
  à 40 µm, n = 1,40 à 1,50 et d = 1,5 µm). Le critère y présente probablement deux maxima voisins le long de z,
  l'un au centre de la sphère et l'autre à son point focal. Le maximum retenu bascule alors de l'un à l'autre
  selon de faibles différences d'amplitude. C'est à confirmer en traçant le profil axial du critère.
- **Biais physique, sur l'hologramme exact :** le pic du critère est en aval du centre vrai, vers la caméra.
  Ce décalage croît avec la taille et l'indice : de −0,03 µm (0,8 µm, n = 1,354) à −2,4 µm (1,9 µm,
  polystyrène). C'est l'effet de lentille de la sphère, décrit par Cheong et al. (2010). Pour une sphère
  bactérienne de 1,5 µm, il vaut environ −0,5 µm. Une bactérie couchée présente 0,7 à 0,9 µm d'épaisseur
  selon z, donc un décalage plus proche de celui de la sphère de 0,8 µm. C'est cohérent avec le biais de
  −0,06 µm mesuré sur les hologrammes denses de bactéries.

## Convergence avec le pas de propagation

Script : `convergence_pas_z.py`. Résultats : `convergence_pas_z/` (`convergence_pas_z.csv`,
`convergence_pas_z.png`). Option `--pas` ajoutée à `generer_bpm_sphere_unique.py`.

![Convergence avec le pas](convergence_pas_z/convergence_pas_z.png)

**Pourquoi ce test.** Le simulateur écrit l'objet dans un masque **binaire** : un voxel appartient à
l'objet si le centre de sa tranche y tombe. Avec un pas de 0,5 µm, une sphère de 0,8 µm centrée sur un
plan n'occupe qu'une tranche, soit une épaisseur optique de 0,5 µm. Décalée de 0,2 µm, elle en occupe
deux, soit 1,0 µm. Les bactéries sont insérées de la même façon (`insert_bact_kernel`), avec un z tiré
au hasard. Pour une bactérie couchée de 0,7 à 0,9 µm, l'épaisseur optique vaut ainsi de 0,56 à 1,43 fois
la vraie (σ 30 %) au pas de 0,5 µm, de 0,67 à 1,33 au pas de 0,25 µm, et de 0,83 à 1,17 au pas de
0,125 µm. Le centre du masque s'écarte du z vrai de 0,08, 0,05 et 0,03 µm (σ) respectivement. Ces
chiffres viennent d'un tirage Monte-Carlo.

**Protocole.** Trois objets : n = 1,354 avec d = 0,8 et 1,5 µm, et la bille (1,58 ; 1,9 µm). Deux
positions de la sphère : zc = 20 µm, sur un plan, et zc = 20,2 µm, hors plan. Trois pas : 0,5, 0,25 et
0,125 µm. Le volume fait 50 µm de profondeur.

| objet | pas (µm) | corrélation (sur plan / hors plan) | contraste BPM / Mie (sur plan / hors plan) |
|---|---:|---:|---:|
| n = 1,354, d = 0,8 µm | 0,5 | 0,986 / 0,988 | **0,96 / 1,20** |
| | 0,25 | 0,996 / 0,992 | 1,11 / 1,08 |
| | 0,125 | 0,996 / 0,996 | 1,07 / 1,03 |
| n = 1,354, d = 1,5 µm | 0,5 | 0,994 / 0,984 | 1,04 / 0,93 |
| | 0,25 | 0,998 / 0,998 | 0,97 / 1,00 |
| | 0,125 | 0,999 / 0,999 | 0,98 / 1,00 |
| bille, 1,58, 1,9 µm | 0,5 | 0,961 / 0,970 | 1,07 / 0,92 |
| | 0,25 | 0,990 / 0,986 | 1,02 / 1,02 |
| | 0,125 | **0,992 / 0,993** | **1,01 / 1,02** |

- **La BPM converge vers Mie quand le pas diminue.** L'écart quadratique relatif des franges passe de
  0,13–0,29 au pas de 0,5 µm à 0,06–0,12 au pas de 0,125 µm.
- **Au pas de 0,5 µm, l'erreur est dominée par la discrétisation, et non par la BPM elle-même.** Le
  contraste d'une sphère de 0,8 µm passe de 0,96 à 1,20 selon qu'elle est centrée sur un plan ou décalée
  de 0,2 µm, comme le prévoit le masque binaire.
- **Les +7 à 9 % de contraste de la bille venaient aussi de la discrétisation.** Au pas de 0,125 µm,
  l'écart n'est plus que de 1 à 2 %, avec une corrélation de 0,992. La BPM reste donc valable jusqu'au
  déphasage de 4,5 rad de la bille, à condition d'un pas fin.
- **Le pic du critère bouge peu**, dans la plupart des cas à moins de 0,05 µm de celui de Mie. Mais
  l'estimateur a lui-même une résolution d'environ 0,1 µm. Sur l'hologramme exact de Mie, déplacer la
  sphère de 0,2 µm change le décalage pic − centre de 0,07 à 0,13 µm, alors qu'il devrait être invariant
  par translation. La sphère de 1,5 µm hors plan oscille de −0,39 à +0,31 µm sans converger, ce qui
  appuie l'hypothèse de deux maxima voisins du critère le long de z.

## Conclusions

1. **Le simulateur BPM est validé par Lorenz-Mie dans le régime des bactéries** (Δφ de 0,2 à 0,4 rad) :
   corrélation des franges ≥ 0,986, contraste à 4 % près, et position du pic du critère identique à 0,03 µm
   près. C'est le résultat à mettre dans l'article.
2. **Pour les billes de polystyrène de 1,9 µm**, la BPM au pas de 0,5 µm surestime l'amplitude des franges
   de 7 à 9 %, mais le critère de focus culmine au même endroit qu'avec Mie. Cet écart vient de la
   discrétisation : au pas de 0,125 µm, il tombe à 1–2 % (corrélation 0,992).
3. **Au pas de 0,5 µm, l'erreur dominante est le masque binaire en z, et non la BPM.** L'épaisseur optique
   d'un objet de moins d'un micromètre dépend de sa position par rapport aux tranches, à ±30 % près pour une
   bactérie couchée. Un pas de 0,25 µm ramène cette fluctuation à ±12 %, et l'accord des franges à
   0,992–0,998 de corrélation.
4. **Le maximum du critère de focus est décalé vers la caméra**, et ce décalage croît avec la taille et
   l'indice de l'objet, jusqu'à −2,4 µm pour la bille. C'est un biais physique, présent dans l'hologramme
   exact, à signaler dans l'article. Pour mesurer le coefficient de diffusion des billes, il est sans effet
   s'il est constant, ce qui est le cas ici (−2,3 à −2,4 µm à 20 et 40 µm).
5. **Une sphère isolée sur fond sans bruit peut se souder, dans la segmentation, aux franges proches du plan
   de l'hologramme** quand elle en est à 20 µm ou moins. Cela fausse le barycentre de plusieurs micromètres.
   C'est un artefact de ce protocole, dont le fond est artificiellement calme. Il faudra vérifier qu'il ne se
   produit pas dans le pipeline réel pour les objets proches du plan de l'hologramme.

## Fichiers

- `resultats/comparaison.csv` : une ligne par distance (franges et localisation, avec et sans bruit).
- `resultats/synthese.png` : la figure de synthèse, à refaire sans recalcul avec
  `python report_mie/comparaison_bpm_mie.py --figures`.
- `resultats/profils_radiaux.png` : profils azimutaux du contraste, BPM et Mie.
- `resultats/hologrammes_z20.png` : BPM, Mie et différence à 20 µm.
- `simulations_bpm/` : les hologrammes BPM et leurs paramètres.
- `convergence_pas_z/` : convergence avec le pas de propagation (CSV, figure, hologrammes, journal).
  La figure se refait avec `python report_mie/convergence_pas_z.py --figures`.
- `carte_validite/` : carte de validité (CSV, figure, hologrammes BPM et Mie en cache, journal). La figure
  se refait sans recalcul avec `python report_mie/carte_validite_bpm.py --figures`.
