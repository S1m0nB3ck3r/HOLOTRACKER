# Fond global ou médiane glissante : Locate et Link sur manip3

2026-12-18. La médiane glissante apporte-t-elle quelque chose à la détection et au suivi, comparée à
un fond calculé une fois pour tout le film ?

## Données

Les deux films ont été produits avec `code_mean` sur les images 100 à 1198 de
`HOLOGRAM_DATA/REEL/manip3`, soit 1 099 images de 1 024 × 1 024 pixels :

| Film | Fond | Répertoire |
|---|---|---|
| fond global | logarithmique (moyenne géométrique) de toutes les images | `manip3/global_mean/cleaned` |
| médiane glissante | médiane interpolée sur W = 95 images, aucune exclusion | `manip3/mediane/cleaned` |

Le nom du répertoire `global_mean` est trompeur : son `parameters.json` indique bien un fond global
**logarithmique**. Les images sont en BMP 8 bits : gris = 128 + 256 × (I/fond − 1).

## Méthode

**Locate.** C'est le pipeline du GUI (`script_localisation_pipeline_local_MAD_CCL.py`) : 660 nm,
n = 1,33, ×40, pixel de 7 µm, SUM_OF_VARIANCE sur 9 pixels, seuil local MAD (mailles de 64 × 64 × 25),
CCL en connectivité 26. Il y a deux écarts avec Locate.
- **Le volume va de 10 à 119,5 µm** (220 plans de 0,5 µm), là où se trouvent les objets de manip3.
  Avec un volume partant de 0, un quart des détections tombaient dans les deux premiers micromètres :
  le plan de l'hologramme, ou des objets hors du volume ramenés sur son bord.
- **Les images ne sont pas redivisées par leur moyenne**, puisqu'elles sont déjà divisées par leur
  fond. Elles sont seulement décodées en I/fond. Dans le GUI, cela revient à décocher la soustraction
  de la moyenne : sur deux images, le gris brut et le rapport décodé donnent les mêmes 173 objets, aux
  mêmes positions à 4 × 10⁻¹⁰ m près (le passe-haut retire la constante, et le seuil MAD ne dépend pas
  du gain).

Le script `locate_scan_K.py` calcule la propagation, le focus et les mailles une fois par image,
puis seuille à plusieurs K. À K = 25 et sur 5 images, il donne exactement les détections du CLI :
mêmes objets, mêmes voxels, positions à 1,4 × 10⁻¹⁰ m près (l'écart habituel de `atomic_add`).

**Choix de K, sur 20 images** (une toutes les 55, dans chaque film ; `choose_K.py`,
`K_choice_20_images.csv`). Le critère est qu'il ne reste pas une multitude de petits résidus.

| K | 15 | 21 | 25 | **30** | 35 | 40 | 50 |
|---|---|---|---|---|---|---|---|
| résidus isolés (≤ 5 voxels, à plus de 3 µm d'un objet) / image, global | 14,1 | 4,9 | 3,5 | **1,7** | 1,3 | 2,0 | 1,5 |
| idem, médiane | 13,5 | 4,5 | 3,3 | **1,6** | 1,6 | 1,5 | 1,1 |
| objets > 100 voxels / image, global | 106 | 81 | 74 | **65** | 59 | 53 | 44 |
| idem, médiane | 87 | 70 | 64 | **58** | 54 | 50 | 43 |

Les résidus isolés tombent à un plancher d'environ 1,5 par image à K = 30, pour les deux fonds. Au-delà,
monter K ne retire plus de bruit et ne fait que perdre des objets. Les petites composantes qui
restent sont à plus de 80 % collées à un objet : ce sont des morceaux de cet objet le long de Z, pas
des résidus. **K = 30 est retenu pour les deux fonds.** Les films entiers ont aussi été passés à
K = 25 et 40 pour vérifier que la conclusion n'en dépend pas.

**Link.** Le chaînage utilise trackpy avec les réglages de Link (rayon de 5 µm sur chaque axe,
mémoire 1, comme `utils/comparer_methodes_film.py`). Une différence : la **recherche adaptative** de
trackpy est activée (rayon réduit localement par pas de 0,9, jusqu'à 1 µm au plus bas). Sans elle,
trackpy abandonne quelque part dans le film pour la plupart des K, et Link s'arrêterait sur la même
erreur (`SubnetOversizeException`). Les mesures (`analyse_tracks.py`) :
- **persistance** : la part des détections dans une trajectoire d'au moins 3 images ;
- **hasard** : la même chose après une translation aléatoire de chaque image. C'est ce que le
  bruit chaîne par hasard à cette densité ;
- **trajectoires longues** (≥ 20 images), **immobiles** si leur rayon de giration en XY est sous
  0,5 µm, mobiles sinon.

**Comparaison objet par objet** (`compare_backgrounds.py`). Dans chaque image, les détections des
deux films sont appariées une à une à moins de 3 µm en 3D. Chaque détection non appariée est classée
d'après sa trajectoire dans son propre film.

## Résultats (film entier, K = 30)

| | fond global log | médiane glissante |
|---|---|---|
| détections / image | 99,8 | 92,1 |
| groupes XY / image (≈ objets, voir plus bas) | 66,5 | 56,3 |
| persistance | 0,90 | 0,87 |
| chaînages dus au hasard / image | 0,9 | 0,3 |
| détections en trajectoires longues **mobiles** / image | 53,7 | 49,9 |
| trajectoires longues mobiles | 680 | **748** |
| détections en trajectoires longues **immobiles** / image | **9,8** | **2,0** |
| trajectoires longues immobiles | **186** | **54** |
| pas médian d'une mobile, longueur médiane | 0,94 µm/image, 45 images | 0,96 µm/image, 43 images |

**Ce que voient les deux, ce que voit un seul.** 70 détections par image sont communes. Le reste se
répartit ainsi :

| non appariées, par image | courte (< 3) | moyenne (3-19) | longue mobile | longue immobile |
|---|---|---|---|---|
| vues par le fond global seul | 5,4 | 10,7 | 5,8 | **7,9** |
| vues par la médiane seule | 7,9 | 11,6 | 2,5 | 0,1 |

Le même tableau à K = 25 et à K = 40 donne 9,7 et 5,7 détections longues immobiles par image vues par
le fond global seul, contre 0,16 et 0,09 pour la médiane. **La conclusion ne dépend pas de K.**

**Les objets immobiles du fond global sont des résidus de fond, pas des bactéries arrêtées.**
(`diagnose_immobile.py`, `results/diagnose_K30.txt`)
- Une bactérie qui s'arrête reste visible dans le film à la médiane pendant environ W/2 = 47 images,
  puis s'efface à mesure qu'elle entre dans le fond. Or, dès les 10 premières images des trajectoires
  immobiles du fond global, la médiane ne voit l'objet que dans 24 % des cas.
- Ces trajectoires durent 36 images en médiane. Un objet réel resté 36 images au même endroit est
  présent dans moins de la moitié de la fenêtre de 95 images : la médiane ne peut pas l'absorber, elle
  devrait le voir.
- Elles se concentrent au bord du volume (10 % sous 10,3 µm) et vers 92 µm.

C'est la signature d'une structure fixe dont l'intensité varie au fil du film, et que la moyenne
globale ne peut pas suivre. La courbe D(τ) de l'onglet Generate de `code_mean` sur ce film montrait
cette dérive : divisé par la moyenne arithmétique globale, D(τ) monte encore au-delà de 50 images ;
divisé par la médiane glissante, il plafonne.

À l'inverse, les 7 longues trajectoires immobiles de la médiane (au moins 60 images) sont vues aussi
par le fond global, dans 100 % de leurs images : ce sont de vrais objets fixes.

**Les « mobiles » vues par un seul fond.**
- Fond global : 43 des 680 trajectoires mobiles sont surtout vues par lui. Elles avancent de
  0,16 µm/image et restent dans 0,77 µm (rayon de giration), vers 84-96 µm. Ce sont les mêmes
  résidus, juste au-dessus du seuil d'immobilité.
- Médiane : 19 des 748 trajectoires mobiles sont surtout vues par elle. Elles avancent de
  1,08 µm/image et couvrent 6 µm, au cœur du volume (38 µm en médiane). Ce sont de vraies nageuses.

**La profondeur des détections** (par image, K = 30) le confirme : le fond global a plus de détections
sur le premier plan du volume (14,5 contre 8,9), entre 10 et 20 µm (25,9 contre 19,7) et entre 80 et
100 µm (31,9 contre 25,2). La médiane en a plus entre 20 et 80 µm (46,3 contre 41,0).

## Conclusion

Sur manip3, **la médiane glissante apporte un vrai gain**, à K égal :
- elle retire environ 80 % des objets immobiles parasites (9,8 → 2,0 détections par image en
  trajectoires longues immobiles), qui viennent de la dérive du fond que le fond global ne suit pas ;
- elle trouve 10 % de trajectoires mobiles de plus (748 contre 680), avec la même vitesse et la même
  longueur, sans les fausses mobiles du fond global ;
- son bruit chaîné par hasard est trois fois plus faible.

Elle a un coût, inhérent à la méthode : **une bactérie immobile plus de W/2 ≈ 47 images entre dans le
fond et disparaît**. Pour suivre des nageuses, c'est sans conséquence. Pour compter des bactéries
adhérentes, il faut un fond global, ou une fenêtre bien plus longue que leur temps d'arrêt.

## Limites

- Il n'y a pas de vérité terrain. Les conclusions reposent sur la persistance, la comparaison
  croisée des deux fonds et la signature temporelle des objets immobiles.
- Les deux fonds ne diffèrent pas que par leur caractère glissant : l'un est logarithmique et global,
  l'autre médian et glissant. Une médiane globale ou une moyenne glissante séparerait les deux effets.
- Les seuils de classement (immobile sous 0,5 µm, longue à partir de 20 images) sont des choix. Le
  test de la médiane ne dépend pas de ce découpage.

## À noter pour Locate : un objet donne plusieurs détections empilées en Z

Le constat vaut pour les deux fonds : à K = 30, 57 % (global) et 64 % (médiane) des détections ont une
autre détection à moins de 3 µm en XY dans la même image. Au hasard, à cette densité, on en attendrait
environ 8 %. Ces paires sont à 0,5-0,6 µm l'une de l'autre en XY (médiane), mais à 5,5 µm en Z. Le profil de
focus d'un objet a plusieurs maxima le long de Z, et la CCL les sépare. Le nombre de groupes XY
(66 et 56 par image) est donc plus proche du nombre d'objets que le nombre de détections (100 et 92).
Ces morceaux se suivent ensemble et forment des trajectoires parallèles. C'est une limite de la CCL
déjà signalée dans le script (« une bactérie à peine au-dessus du seuil se fragmente »). Elle mérite
une étude à part.

## Reproduire

```bash
# choix de K sur 20 images de chaque film (liens durs d'une image sur 55 dans un répertoire temporaire)
python report_fond_glissant/locate_scan_K.py <20 images> <sortie> --K 10 12 15 18 21 25 30 35 40 50 60 80
python report_fond_glissant/choose_K.py report_fond_glissant/K_choice_20_images.csv global_log=<sortie global> sliding_median=<sortie médiane>
# films entiers (22 min chacun sur une Quadro RTX 3000)
python report_fond_glissant/locate_scan_K.py HOLOGRAM_DATA/REEL/manip3/global_mean/cleaned report_fond_glissant/results/global_log --K 25 30 40
python report_fond_glissant/locate_scan_K.py HOLOGRAM_DATA/REEL/manip3/mediane/cleaned report_fond_glissant/results/sliding_median --K 25 30 40
python report_fond_glissant/analyse_tracks.py report_fond_glissant/results global_log sliding_median
python report_fond_glissant/compare_backgrounds.py report_fond_glissant/results global_log sliding_median
python report_fond_glissant/diagnose_immobile.py report_fond_glissant/results global_log sliding_median 30
```

`results/` contient les CSV de Locate (`locate_K*.csv`), les détections chaînées (`linked_K*.csv`),
une ligne par trajectoire (`tracks_K*.csv`), `scan_K.csv`, `compare_global_log_sliding_median.csv` et
les sorties texte des diagnostics.
