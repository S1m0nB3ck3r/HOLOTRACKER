# Benchmark de l'article : détection selon la densité, quatre seuils

Script : `benchmark.py`. Résultats : `resultats_ss11_hp15_m64x25/`. Exécuté le 2026-12-04.

## Réglages

- Simulations : `SIMULATED HOLO/` (simulateur multislice de Simu-Bacteria-Holograms), pixel de 7 µm, ×40,
  N = 10 à 500 bactéries par hologramme, 10 hologrammes par densité, soit 15 800 objets.
- Reconstruction : 240 plans de 0,5 µm depuis le capteur ; filtre passe-haut seul (15) ; SUM_OF_VARIANCE,
  `sum_size` 11 ; CCL3D en connexité 26 ; barycentre pondéré.
- Seuils comparés :
  - global σ et local MAD, les deux modes du GUI ;
  - local σ (scripts) et global MAD, en comparaison.

  Les mailles locales font 64 × 64 × 25 voxels, soit 11,2 × 11,2 × 12,5 µm. K est balayé de 2,5 à 250
  (19 valeurs, échelle logarithmique), puis optimisé sur le F1 pour chaque densité ; on retient aussi le
  meilleur K unique.
- Appariement : glouton, à 3 µm en XY et 5 µm en Z.

## Résultats

### 1. Le découpage en mailles améliore la détection ; l'estimateur robuste, non

| seuil | F1 moyen, K par densité | F1 moyen, K unique | K unique | F1 à N = 500 (K par densité) |
|---|---:|---:|---:|---:|
| global σ | 0,969 | 0,954 | 11,6 | 0,930 |
| global MAD | 0,969 | **0,927** | 32,3 | 0,929 |
| local σ | **0,978** | **0,971** | 25 | 0,952 |
| local MAD | **0,978** | 0,970 | 25 | **0,955** |

- Les deux seuils locaux se valent et dépassent les deux globaux.
- Le global MAD ne fait pas mieux que le global σ :
  - à K optimisé, il est identique ;
  - avec un K unique, il fait moins bien, car son K optimal varie davantage avec la densité (de 54 à 19,
    contre 19 à 9).

  Le gain vient donc du découpage en mailles, qui suit le fond diffus. Le remplacement de l'écart-type par
  le MAD n'y est pour rien. C'est ce que la comparaison devait isoler.
- Pour le local MAD, le K optimal décroît de 42 (N = 50) à 15 (N = 500). Le K unique de 25 ne coûte que
  0,008 de F1 en moyenne, et 0,034 à N = 500.

### 2. Local MAD selon la densité (K optimal par densité)

| N | précision | rappel | F1 | rappel couchées | rappel debout | σX (µm) | σY (µm) | biais Z (µm) | σZ (µm) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 0,023 | 0,029 | −0,051 | 0,134 |
| 50 | 0,979 | 0,984 | 0,981 | 0,984 | 1,000 | 0,055 | 0,043 | −0,060 | 0,162 |
| 100 | 0,983 | 0,984 | 0,984 | 0,980 | 0,991 | 0,056 | 0,055 | −0,070 | 0,204 |
| 200 | 0,985 | 0,978 | 0,981 | 0,973 | 0,993 | 0,075 | 0,068 | −0,061 | 0,259 |
| 300 | 0,981 | 0,962 | 0,972 | 0,950 | 0,990 | 0,088 | 0,090 | −0,053 | 0,354 |
| 500 | 0,967 | 0,943 | 0,955 | 0,924 | 0,974 | 0,099 | 0,088 | −0,057 | 0,373 |

- Le F1 reste au-dessus de 0,98 jusqu'à N = 200, soit 200 bactéries dans 179 × 179 × 100 µm³. Il vaut
  0,955 à N = 500.
- Les bactéries couchées sont perdues en premier : à N = 500, on en retrouve 92 %, contre 97 % des debout.
- En XY, l'erreur n'a pas de biais et son écart-type vaut 0,02 à 0,10 µm, soit moins d'un pixel objet
  (0,175 µm).
- En Z, le biais est de −0,05 à −0,08 µm, quels que soient le seuil et la densité, et l'écart-type passe
  de 0,13 à 0,37 µm. On retrouve le biais déjà observé avec les autres critères : il vient du volume de
  focus, pas du seuil.

### 3. Séparation minimale

Toutes densités confondues, le rappel vaut environ 0,6 sous 3 µm de séparation, 0,85 entre 3 et 4 µm, puis
dépasse 0,9 au-delà de 4 µm. La séparation minimale est donc d'environ **4 µm**, soit 2,5 longueurs de
bactérie. Les quatre seuils ont la même courbe : deux bactéries trop proches fusionnent dans une seule
composante, quel que soit le seuil.

### 4. Effet de bord : à examiner avant d'écrire le § 3.3

| distance au bord | < 2 µm | 2–4 | 4–6 | 6–8 | 8–10 | 10–15 | 15–20 | > 20 µm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| global σ | 0,68 | 0,78 | 0,80 | 0,82 | 0,89 | 0,91 | 0,95 | 0,97–0,98 |
| local MAD | 0,81 | 0,88 | 0,89 | 0,92 | 0,93 | 0,95 | 0,97 | 0,98 |

- Le rappel baisse nettement à moins de 15 µm du bord. Le seuil local compense une partie de cette perte :
  0,81 contre 0,68 à moins de 2 µm.
- La bande de 10 µm le long du bord contient **21 % des objets** (3 358 sur 15 800). Elle pèse donc sur
  le rappel global.
- Cette mesure ne dit pas encore si le zero padding aiderait. Deux causes sont possibles :
  1. les franges coupées par le capteur sont perdues ; aucun zero padding n'y remédie ;
  2. le champ défocalisé se replie dans la reconstruction ; un zero padding le corrigerait.

  Pour trancher, il suffit de **reconstruire les mêmes hologrammes avec un zero padding** (hologramme complété
  par sa moyenne, propagation plan par plan, puis recadrage) et de comparer les deux courbes. Tant que ce
  test n'est pas fait, l'article ne peut pas affirmer que le zero padding est inutile à la reconstruction.

### 5. Temps par hologramme (médiane, Quadro RTX 3000)

| étape | ms |
|---|---:|
| propagation de 240 plans | 152 |
| focus SUM_OF_VARIANCE, `sum_size` 11 | 385 |
| statistiques du local MAD | 22 |
| seuil interpolé + CCL + barycentres (local) | 280 |
| seuil + CCL + barycentres (global) | 88 |

Avec le local MAD, un volume de 1024 × 1024 × 240 se traite en **environ 0,85 s**, sans compter la lecture du
fichier. Le temps du global σ (425 ms pour la moyenne et l'écart-type) est propre à cette machine : sans
nvcc, CuPy n'utilise pas CUB pour ses réductions (voir CLAUDE.md).

## Figures

- `detection_vs_densite.png` : précision, rappel et F1 (Fig. 8 de l'article).
- `rappel_orientation.png` : bactéries couchées et debout.
- `erreur_XYZ_vs_densite.png` : erreurs de position.
- `rappel_vs_plus_proche_voisin.png` : séparation minimale.
- `rappel_vs_distance_bord.png` : effet de bord.
- `K_optimal_vs_densite.png` : K optimal selon la densité.
