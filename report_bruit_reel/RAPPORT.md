# Fond et bruit des hologrammes réels de Film REF 2, comparés aux simulations (2026-12-16)

Question de Simon : le benchmark des films simulés (F1 ≈ 0,998) est-il trop bon parce que les hologrammes
simulés n'ont ni le fond ni le bruit d'un vrai film ? Script : `mesure_bruit.py` (CPU, 3 min).

**Jeux comparés :**
- **réel** : les trois fenêtres de 100 images de Film REF 2 (`HOLOGRAM_DATA/REEL/bacteria2/1, 2, 3`), divisées
  par l'hologramme moyen du film complet (3 000 images), comme dans Locate. La fenêtre 1 est aussi divisée par
  la moyenne de ses seules 100 images (« moyenne locale »).
- **simulé** : `SIMU FILM STATISTIQUE` N = 50, 100, 200, divisés par la moyenne de leurs 100 images, comme le
  fait le CLI. Le bruit des simulations est un bruit blanc gaussien additif d'écart-type 0,015 du fond, sur un
  fond uniforme (`film_common.render`).

R_t = I_t / M, normalisé à une moyenne de 1. Les écarts-types sont robustes : 1,4826 × MAD.

## Résultats

| | Réel (3 fenêtres) | Réel, moyenne locale | Simulé N50 / N100 / N200 |
|---|---|---|---|
| Hologramme brut I / moyenne (fond fixe) | **0,135** | 0,135 | 0,012 / 0,012 / 0,025 |
| Résidu R − 1, ce que Locate propage | **0,021–0,027** | 0,017 | 0,016 / 0,018 / 0,020 |
| Résidu fixe sur la fenêtre, moyenne_t(R) − 1 | **0,013–0,021** | 0 | 0 |
| Changement d'une image à la suivante, (R_t − R_t+1)/√2 | **0,011** | 0,011 | 0,017 |
| Corrélation de ce changement à 1 px / 2 px | **0,23 / 0,16** | 0,23 / 0,16 | 0,04–0,12 / 0,03–0,07 |
| Fluctuation globale de l'éclairage | 0,06–0,09 % | | 0 |

Densité spectrale du changement d'une image à l'autre, par bande de rayon de Fourier :

| Bande (px de Fourier) | 1–15 | 15–50 | 50–150 | 150–244 | 244–362 | 362–512 |
|---|---|---|---|---|---|---|
| Réel (3 fenêtres) | 1,8–2,3e-3 | 0,8–1,0e-3 | 6,2–6,6e-4 | 2,0e-4 | **1,2e-4** | **1,2e-4** |
| Simulé N50 | 2,4e-4 | 3,2e-4 | 3,8e-4 | 2,6e-4 | 2,3e-4 | 2,3e-4 |

Figures : `spectres.png` (DSP de R − 1 et du changement d'une image à l'autre), `extraits.png` (R − 1 au centre
de l'image), `bruit_selon_niveau.png`.

## Lecture

1. **Au-delà de r ≈ 245–250 pixels de Fourier (NA ≈ 0,90–0,92), les hologrammes réels ne contiennent que du
   bruit**, un plancher plat. C'est la pupille de l'objectif, en éclairage cohérent. La chute est nette (facteur 2 à
   3 sur 12 pixels) là où du contenu fin monte jusqu'à la pupille : surtout le résidu fixe du fond, les franges
   fines des poussières lointaines. Le signal des bactéries, lui, décroît progressivement jusqu'au plancher vers
   245 ; avec la moyenne locale, qui retire ce résidu, il n'y a plus de marche nette. Les
   simulations n'ont pas de pupille. Conséquences :
   - sur les données réelles, un **passe-bas à 244 px ne retire que du bruit**, à peu près 80 % de la puissance
     du bruit blanc (la surface du carré de Fourier hors du disque de rayon 244), sans perte de signal ;
   - pour être réalistes, les simulations devraient filtrer le champ par cette pupille avant de prendre |·|².
2. **Le bruit blanc des pixels est deux fois plus faible en variance que celui des simulations** : plancher de
   1,2e-4 contre 2,3e-4, soit σ ≈ 0,011 contre 0,015. Sur ce point, les simulations sont pessimistes. Le bruit
   ne croît pas avec le niveau comme un bruit de photons. Il double toutefois sur les 13 % de pixels les plus
   clairs de l'hologramme moyen (> 140 niveaux de gris), peut-être des franges claires du fond fixe qui vibrent.
   C'est une hypothèse, non vérifiée.
3. **Ce qui manque aux simulations, c'est un fond structuré, pas du bruit blanc.**
   - L'hologramme brut réel varie de 13,5 % : un motif fixe de franges et d'anneaux, venant des poussières et
     des optiques. La division par l'hologramme moyen le retire, mais pas entièrement.
   - Sur une fenêtre, il reste un résidu fixe de 1,3 à 2,1 % : le fond a dérivé au cours des 3 000 images, et des
     bactéries peu mobiles ont laissé leur empreinte dans la moyenne. Ce résidu est de l'ordre du bruit simulé,
     mais il ressemble à des objets (`extraits.png`).
   - D'une image à l'autre, le réel fluctue aussi de façon corrélée dans l'espace (corrélation de 0,23 à 1 px).
     Ces fluctuations ont 7 fois plus de puissance que le simulé sous r = 15 (retirées par le passe-haut 15), et
     2 à 2,5 fois plus entre 15 et 150 : dans la bande du signal.
4. **Le signal des objets est bien plus fort dans le réel** : la DSP de R − 1 est 5 à 10 fois celle du simulé N50
   entre 15 et 244 px, pour ~53 bactéries suivies par image. Explications possibles, non départagées :
   - un contraste réel plus élevé que celui des bâtonnets simulés (n = 1,354) ;
   - plus d'objets, y compris hors du volume ;
   - le résidu fixe du point 3.
5. **Diviser par la moyenne locale** (100 images) réduit le résidu de 0,027 à 0,017, parce qu'elle suit la dérive
   du fond. Mais elle garde l'empreinte des bactéries immobiles : `bacteria2/README.md` recommande la moyenne du
   film complet. C'est le cas que viserait le nettoyage de l'hologramme moyen plan par plan, une idée à tester.

## Conséquences pour le benchmark des films simulés

- Le benchmark n'est pas « trop facile » sur tous les plans. Son bruit blanc est **plus fort** que le réel, mais
  il n'a **ni la pupille NA 0,9, ni le fond structuré résiduel, ni les fluctuations corrélées**. Ce sont elles
  qui créent de fausses détections ressemblant à des objets, et qui font perdre les bactéries couchées, les
  moins contrastées.
- **Choix du passe-bas** : le balayage sur simulations ne peut pas montrer ce que le passe-bas 244 apporterait au
  réel, puisque les simulations n'ont pas de coupure. Sur un vrai film, 244 px (= NA de l'objectif) est le choix
  naturel : il ne coupe que du bruit. 150 px couperait du signal (bande 150–244).
- Pour rendre les simulations réalistes, par ordre de simplicité :
  1. filtrer le champ par la pupille NA 0,90 au plan du capteur ;
  2. ramener le bruit blanc à σ ≈ 0,011 ;
  3. ajouter le fond structuré : multiplier chaque image simulée par le résidu réel d'une fenêtre,
     moyenne_t(R) de Film REF 2, et éventuellement par des fluctuations corrélées. Approche plus complète :
     des hologrammes hybrides, avec des objets simulés dans de vraies images
     (`Simu-Bacteria-Holograms/Hybrid_REAL_SIMU_HOLOGRAMS`).

## Autres acquisitions de la même caméra (2026-12-16)

`C:/TRAVAIL/developpement/imagesHolo`, hors dépôt : les 100 premières images de chaque jeu en 1024 × 1024,
divisées par la moyenne de ces 100 images (pas d'hologramme moyen du film complet). Film REF (`bacteria 1`) est
divisé par son propre hologramme moyen (100 images). Les colonnes sont celles du tableau ci-dessus ; « coupure »
est le rayon de la chute la plus nette du spectre de R − 1.

| Jeu | Coupure (px ; NA) | Brut | Résidu R − 1 | Image à image | Corr. 1 px |
|---|---|---|---|---|---|
| Film REF 2 (3 fenêtres) | 249–250 ; 0,92 | 0,135 | 0,021–0,027 | 0,011 | 0,23 |
| Film REF (`bacteria 1`) | pas de marche nette | 0,136 | 0,021 | 0,015 | 0,38 |
| holo_BACT_01_07_2020/SimonBactos | 251 ; 0,92 | 0,141 | 0,022 | 0,019 | 0,63 |
| 1000im_manip3 | pas de marche nette | 0,097 | 0,016 | 0,013 | 0,11 |
| 20um_bon_40X | pas de marche nette | 0,108 | 0,012 | 0,010 | 0,05 |
| debit_100ul_stop_100hz | pas de marche nette | 0,034 | 0,020 | 0,018 | 0,03 |
| Holo09_12_19, Holo_17_12_19 Focal / NF | 320–323 (NA 1,18 si 0,175 µm/px) | 0,17–0,26 | 0,08–0,16 | 0,07–0,11 | 0,75–0,85 |
| Simulé N50 / N100 / N200 | pas de marche | 0,012–0,025 | 0,016–0,020 | 0,017 | 0,04–0,12 |

- Le plancher de bruit blanc est le même sur toutes les acquisitions de cette caméra (DSP 1,2–1,3e-4 au-delà de
  r = 362, σ ≈ 0,011), sauf `debit_100ul_stop_100hz` (3,2e-4). Le bruit blanc simulé (2,3e-4) est au-dessus.
- Holo09 et Holo_17 (2019) sont d'une autre nature : coupure à r ≈ 320, impossible avec 0,175 µm/pixel et un
  objectif à sec (donc une autre optique ou un autre grandissement), et un fond et des fluctuations 5 à 10 fois
  plus forts (billes denses en PTV ?). Ils ne servent pas de référence pour les films de bactéries.
- SimonBactos (2020) ressemble beaucoup à Film REF 2 (même coupure, même résidu) mais fluctue davantage d'une
  image à l'autre, de façon plus corrélée.

## Jeu de fonds structurés `HOLOGRAM_DATA/REEL/FONDS_STRUCTURES` (2026-12-16)

Créé par `creer_fonds_structures.py` à partir de Film REF (`bacteria 1`) et des trois fenêtres de Film REF 2.
Fond de l'image t = médiane temporelle des images brutes sur 21 images (t ± 10), 100 fonds par source. Exemple :
`fond_exemple.png`.

| Source | Résidu du fond / sa moyenne (`sigma_fond`) | Variation d'une image à l'autre | Image / fond − 1 (`sigma_reste`) |
|---|---|---|---|
| bacteria_1 | 0,010 | 0,0034 | 0,014 |
| bacteria2_1, _2, _3 | 0,008–0,009 | 0,003 | 0,013 |

- Le fond garde le motif fixe, sa dérive et les vibrations lentes. Il perd les nageuses et presque tout le bruit
  des pixels, à rajouter par le générateur au niveau réel (σ ≈ 0,011).
- **Limite** : il garde aussi les bactéries immobiles ou presque (`fond_exemple.png`, 3e image : fond divisé par
  la moyenne du film complet). Divisé par sa propre moyenne sur 100 images, comme le fera Locate sur un film
  composé, il en reste un résidu de 0,008–0,010. Ce sont de vrais objets sans vérité terrain : un benchmark sur
  fond structuré doit d'abord les repérer (Locate sur les fonds seuls) et ignorer les détections qui leur
  correspondent. L'idée de nettoyer l'hologramme moyen plan par plan les retirerait.

## Niveau des bactéries par rapport au fond : réel contre simulé (2026-12-17)

Question de Simon : les bactéries ressortent-elles du fond au même niveau dans `SIMU FILM STATISTIQUE FOND REEL`
et dans le film réel ? `niveaux_bacteries.py` passe le même pipeline sur les deux, aux réglages de référence
(script `local_MAD_CCL` : SUM_OF_VARIANCE, sum_size 9, K = 25, passe-haut 15). Il traite 20 images par jeu, et
divise chaque image par la moyenne des 100 images de son film.

Pour chaque objet, son **niveau** vaut (pic du focus − médiane de la maille) / (1,4826 × MAD de la maille).
C'est l'unité de K : un objet n'est détecté qu'au-dessus de 25. Seuls les objets à plus de 10 µm des bords
comptent.

Dans le réel, on ne sait pas quels objets sont des bactéries. Film REF 2 en compte environ 42 par image dans
cette zone ; on compare donc les 42 objets les plus forts de chaque image aux bactéries simulées appariées.
Ces 42 incluent aussi des débris fixes, l'approximation est grossière.

| | Réel (fenêtres 1, 2, 3) | Simulé, fond réel (N050) | Simulé, fond uniforme (N050) |
|---|---|---|---|
| σ du fond du volume de focus (médiane au barycentre, × 10⁻³) | 0,017-0,022 | 0,013 | 0,007 |
| Pic absolu des bactéries (× 10⁻³) | 2,0-2,3 (42 plus forts) | 1,56 (appariées) | 1,56 (appariées) |
| Niveau médian des bactéries, en σ du fond | 99-111 (42 plus forts) | 124 (appariées) | 195 (appariées) |
| Niveau des bactéries, 10e-90e centiles | 55-65 / 200-240 | 52 / 272 | 75 / 426 |
| Objets détectés par image | 99-110 | 85 (40 appariés + 45 autres) | 46 (42 + 4) |
| Petits objets (< 50 voxels) par image | 35-41 | 14 | 4 |
| Objets fixes (au même endroit à 1 µm près sur au moins 10 des 20 images) | 45 % | 57 % des non appariés | — |
| Résidu de l'hologramme, I / moyenne du film − 1 | 0,018-0,019 | 0,018 | 0,017 |
| Résidu des fonds seuls | — | 0,011-0,013 | — |

**Ce qui est équivalent :**
- **Le niveau des bactéries par rapport au fond.** Il est presque le même : médiane 124 σ contre 99-111 σ dans
  le réel. Avec le fond uniforme, il était presque deux fois trop haut (195 σ). Les deux distributions se
  recouvrent largement (10e centile 52 contre 55-65).
- **Les objets fixes.** Le jeu au fond réel en contient, comme le réel : ce sont les bactéries immobiles et les
  débris des fonds. Ils représentent 45 non appariés par image, dont 57 % fixes et gros (661 voxels médians).
  Dans le réel, 45 % des objets sont fixes.
- Le résidu de l'hologramme après division par la moyenne du film est le même (0,018).

**Ce qui ne l'est pas encore :**
- **Le fond du volume de focus reste 1,3 à 1,7 fois plus calme que dans le réel** (σ 0,013 contre
  0,017-0,022). Les bactéries réelles sont aussi plus fortes en valeur absolue (environ 1,4 fois), si bien que
  leur niveau en σ se rejoint presque, mais pas pour une bonne raison.
- **Le réel a une population de petits objets à peine au-dessus du seuil**, absente des simulations :
  - dans le réel, la moitié des objets ont un niveau inférieur à 40, et ils font 9 à 13 voxels en médiane,
    soit 35 à 41 petits objets par image ;
  - dans le jeu au fond réel, il n'y en a que 14 par image.
  Ce sont des grains du fond du volume qui passent K = 25 : la queue de la distribution du fond réel est plus
  lourde qu'une gaussienne. Ils viennent des fluctuations rapides et corrélées d'une image à l'autre
  (corrélation 0,23 à 1 px). La médiane glissante de 21 images, qui fait les fonds, les retire.

**Conclusion.** Le jeu au fond réel est bien plus proche du réel que le jeu à fond uniforme, et le niveau des
bactéries y est presque équivalent. Il lui manque la composante rapide et corrélée du bruit réel. Elle
explique le fond plus agité, et une trentaine de petites détections parasites par image. Pour la reproduire,
il faudrait ajouter à chaque image du bruit corrélé dans l'espace, en plus du bruit blanc. Pour le mesurer
directement, on peut prendre la différence entre une image réelle et son fond, une fois retirés les objets.

Fichiers : `niveaux_bacteries.py` → `niveaux_objets.csv` (un objet par ligne), `niveaux_resume.csv`,
`niveaux_bacteries.png` (distributions cumulées du niveau et des voxels).
