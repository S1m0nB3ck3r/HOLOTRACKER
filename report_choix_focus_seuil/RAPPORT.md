# Choix du critère de focus et du type de seuil, sur hologrammes simulés

Scripts :
- `lancer_densite.sh`, `lancer_suite.sh`, `lancer_paires.sh` : les mesures, qui appellent
  `report_benchmark/benchmark.py` et `report_bacteria_pairs/etude_separation_paires.py` ;
- `synthese.py` : les tableaux et les figures de ce dossier.

Exécuté le 2026-12-11. Le détail des commandes est dans `commandes.txt`.

## Question

Le GUI retient SUM_OF_VARIANCE et un seuil local MAD avec K = 25. Ce choix tient-il face aux autres
critères de focus et aux autres seuils, sur des données dont on connaît la vérité ?

## Réglages

- Simulations : `HOLOGRAM_DATA/SIMULATION/BACTERIA/`.
  - Simulateur multislice de Simu-Bacteria-Holograms ; upscale 4 en XY et en Z.
  - Pixel 7 µm, ×40, soit 0,175 µm au plan objet.
  - N = 10 à 500 bactéries par hologramme (10 densités), 10 hologrammes par densité, soit 16 500 objets.
- Reconstruction :
  - 240 plans de 0,5 µm ;
  - passe-haut seul (rayon 15) ;
  - `sum_size` 9 pour tous les critères ;
  - CCL3D en connexité 26, barycentre pondéré, pas de filtre de taille.
- Critères de focus comparés : SUM_OF_VARIANCE (SoV), SUM_OF_GRADIENT, SUM_OF_INTENSITY, TENEGRAD,
  SUM_OF_LAPLACIAN.
- Seuils comparés :
  - global σ (moyenne + K·écart-type) ;
  - global MAD (médiane + K·1,4826·MAD) ;
  - local MAD (le même, par mailles de 64 × 64 × 25 voxels, interpolé) ;
  - local σ, mesuré pour SoV seulement.
- Balayage de K : de 2,5 à 250, en échelle logarithmique. On retient :
  - le meilleur K par densité ;
  - le meilleur K unique, celui qui maximise le F1 moyen sur les dix densités.
- Appariement à la vérité : 3 µm en XY, 5 µm en Z.

## Résultats

### 1. Le seuil : local plutôt que global ; MAD ou σ, peu importe

SUM_OF_VARIANCE, K unique :

| seuil | K unique | F1 moyen | F1 moyen, K par densité | F1 à N = 500 | rappel à N = 500 |
|---|---:|---:|---:|---:|---:|
| global σ | 15 | 0,958 | 0,977 | 0,911 | 0,839 |
| global MAD | 41,7 | 0,951 | 0,977 | 0,840 | 0,725 |
| local σ | 25 | **0,978** | 0,983 | 0,946 | 0,901 |
| local MAD | 25 | 0,976 | **0,983** | **0,946** | **0,904** |

- **Avec un K optimisé à chaque densité, les quatre seuils se tiennent** : F1 moyen de 0,977 à 0,983.
- **Avec un seul K, les seuils globaux décrochent à forte densité.** Le fond diffus monte avec N, et un
  seuil global ne le suit pas.
- **Le gain vient du découpage en mailles, pas de l'estimateur** :
  - global MAD n'améliore pas global σ ;
  - local MAD égale local σ.
- **On retient le MAD pour son calcul en une passe** : 19 ms contre 257 ms pour le σ local, qui
  écrête itérativement (3 passes).

### 2. Le focus : SoV et GRADIENT en tête, SoV plus tolérant sur K

Seuil local MAD, K unique :

| focus | K unique | F1 moyen | F1 à N = 10 | F1 à N = 500 | σz à N = 100 (µm) | temps du focus (ms) |
|---|---:|---:|---:|---:|---:|---:|
| SUM_OF_VARIANCE | 25 | **0,976** | 0,977 | **0,946** | 0,21 | 232 |
| SUM_OF_GRADIENT | 25 | 0,973 | 0,958 | 0,945 | 0,19 | 202 |
| TENEGRAD | 15 | 0,965 | 0,977 | 0,887 | 0,20 | 172 |
| SUM_OF_INTENSITY | 19,4 | 0,946 | 0,914 | 0,886 | **0,57** | 101 |
| SUM_OF_LAPLACIAN | 15 | 0,848 | 0,868 | 0,782 | 0,12 | 151 |

- **SoV et GRADIENT font jeu égal en densité.**
- **SoV tolère mieux un K mal choisi** :
  - le F1 de la pire densité reste ≥ 0,93 pour K = 19,4 comme pour K = 25 ;
  - GRADIENT n'y parvient qu'à K = 25.

  Voir `f1_vs_K_focus.png`.
- **TENEGRAD** demande un K qui dérive avec la densité. Avec un K unique, il tombe à 0,887 à N = 500,
  contre 0,946 pour SoV.
- **SUM_OF_INTENSITY localise mal en Z** : σz de 0,45 à 0,58 µm, contre 0,2 µm pour les autres. Le
  module seul a un maximum axial large.
- **SUM_OF_LAPLACIAN** est nettement en dessous, quel que soit le seuil.
- **Le départage final SoV / GRADIENT se fait sur la séparation des paires** (section 4).

Figures : `f1_vs_densite_focus.png`, `f1_vs_K_focus.png`, `f1_vs_densite_seuils.png`,
`erreur_vs_densite_focus.png`. Tableaux : `densite_focus_seuil.csv`, `densite_par_N.csv`.

### 3. La configuration retenue en détail : SoV, local MAD, K = 25

Résultats dans `resultats_ss9_hp15_m64x25_local-MAD_K25/`, soit 15 613 appariements.

**Détection selon la densité.**

| N | 10 | 20 | 30 | 40 | 50 | 100 | 200 | 300 | 400 | 500 |
|---|---|---|---|---|---|---|---|---|---|---|
| F1 | 0,977 | 0,974 | 0,981 | 0,988 | 0,992 | 0,981 | 0,983 | 0,975 | 0,965 | 0,946 |

- À N = 10, la précision est de 0,956 et le rappel de 1.
- À N = 500, la précision est de 0,993 et le rappel de 0,904.
- À N = 500, les pertes se concentrent sur les bactéries couchées : rappel 0,865, contre 0,972 pour les
  bactéries debout.

**Rappel selon la distance au plus proche voisin.**

| distance (µm) | < 2 | 2–3 | 3–4 | 4–5 | ≥ 5 |
|---|---|---|---|---|---|
| rappel | 0,62 | 0,70 | 0,88 | 0,94 | 0,97–0,98 |

**Rappel selon la distance au bord de l'image.**

| distance (µm) | < 2 | 2–4 | 4–6 | 6–8 | 8–10 | 10–15 | > 20 |
|---|---|---|---|---|---|---|---|
| rappel | 0,81 | 0,87 | 0,91 | 0,96 | 0,94 | 0,97 | 0,99 |

21 % des objets sont à moins de 10 µm d'un bord.

**Erreurs de localisation.**

| axe | biais (µm) | écart-type (µm) | médiane de \|e\| (µm) | 95ᵉ centile de \|e\| (µm) |
|---|---:|---:|---:|---:|
| x | −0,000 | 0,067 | 0,021 | 0,106 |
| y | −0,001 | 0,066 | 0,021 | 0,104 |
| z | −0,072 | 0,250 | 0,126 | 0,476 |

- L'écart-type croît avec la densité : de 0,03 à 0,08 µm en X, de 0,11 à 0,28 µm en Z.
- Le biais en Z, −0,07 µm, est petit devant le pas des plans (0,5 µm).

**Temps par hologramme** (Quadro RTX 3000) :

| étape | temps |
|---|---:|
| propagation | 147 ms |
| focus SoV | 232 ms |
| statistiques du seuil local MAD | 19 ms |
| seuil, CCL et barycentres | 248 ms |

### 4. Séparation des paires, par critère de focus

Mesuré le 2026-12-12 (TENEGRAD et LAPLACIAN refaits ce matin-là après deux interruptions).
`lancer_paires.sh`, jeu `BACTERIA_PAIRS`, 3 répétitions par cas, 1486 paires et 40 témoins isolés,
seuil local MAD, chaque critère à son K unique du banc de densité. Fichiers : `paires_focus.csv`,
`paires_d50_par_classe.csv`, `paires_taux_vs_d_focus.png` (`python report_choix_focus_seuil/synthese.py`).
Résultats bruts dans `report_bacteria_pairs/resultats_K<K>[_<focus>]_rep3/`.

| focus | K | paires résolues | fusion | > 2 objets | d50 aléatoires | largeur du pic en z (témoin) | σz témoin | franges par paire |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LAPLACIAN | 15 | **0,448** | 0,355 | 0,184 | **3,75 µm** | **1,26 µm** | 0,068 µm | 0,54 |
| TENEGRAD | 15 | 0,332 | 0,516 | 0,110 | 6,12 µm | 3,92 µm | 0,085 µm | 0,33 |
| GRADIENT | 25 | 0,274 | 0,508 | 0,143 | 7,12 µm | 2,07 µm | 0,065 µm | 0,54 |
| **VARIANCE (SoV)** | 25 | 0,268 | 0,487 | 0,201 | 7,25 µm | 1,99 µm | **0,055 µm** | 0,76 |
| INTENSITY | 19,4 | 0,213 | 0,737 | 0,025 | 8,20 µm | 7,16 µm | 0,094 µm | 0,10 |

d50 par classe (µm) — couchées perpendiculaires / couchées axe X / debout / aléatoires :
- LAPLACIAN 7,31 / 2,78 / 5,79 / 3,75 ;
- TENEGRAD 7,62 / 3,75 / 6,62 / 6,12 ;
- GRADIENT 9,75 / 4,64 / 8,33 / 7,12 ;
- SoV 8,75 / 4,58 / 8,75 / 7,25 ;
- INTENSITY 11,25 / 6,25 / 7,83 / 8,20.

Les 40 témoins isolés sont détectés par les cinq critères. LAPLACIAN y ajoute 0,2 frange par témoin,
TENEGRAD 0,025, les autres aucune.

**Lecture.**
- Le classement sur les paires **inverse** celui du banc de densité. Le laplacien, dernier en densité
  (F1 moyen 0,848, rappel 0,65 à N = 500), sépare le mieux les paires proches ; TENEGRAD vient ensuite.
- L'explication est la largeur axiale du pic de focus d'une bactérie isolée : 1,3 µm pour le laplacien,
  2 µm pour SoV et GRADIENT, 4 µm pour TENEGRAD, 7 µm pour l'intensité. Un pic étroit sépare deux
  objets voisins, mais le laplacien, qui amplifie le bruit, rate aussi des objets isolés et ajoute des
  franges : ce qu'il gagne sur les paires, il le perd sur tout le reste.
- SoV et GRADIENT sont à égalité sur les paires (0,268 et 0,274 résolues, d50 7,25 et 7,12 µm).
  GRADIENT produit un peu moins d'artefacts (0,54 frange par paire contre 0,76, 14 % de paires
  coupées en plus de deux objets contre 20 %). SoV localise mieux le témoin isolé (σz 0,055 µm contre
  0,065).
- L'intensité fusionne les trois quarts des paires : son pic axial de 7 µm absorbe les deux objets.

**Conséquence pour le choix.** Les paires ne départagent pas SoV et GRADIENT ; elles ne justifient
pas non plus de passer au laplacien, dont la détection est trop mauvaise ailleurs. SoV reste retenu,
pour sa tolérance sur K au banc de densité. Le choix entre SoV et GRADIENT reste serré et doit être
présenté comme tel.

## Conclusion provisoire

- **Seuil : local MAD, K = 25.**
  - Les mailles suivent le fond diffus, ce qui maintient le F1 à forte densité.
  - Le MAD donne le même résultat que le σ itératif, pour un calcul 13 fois plus court.
- **Focus : SUM_OF_VARIANCE**, à quasi-égalité avec GRADIENT.
  - Meilleur F1 moyen, à égalité avec GRADIENT.
  - Le plus tolérant sur K.
  - Une localisation en Z aussi bonne que les meilleurs.
  - Sur les paires, à égalité avec GRADIENT ; le laplacien et TENEGRAD séparent mieux les paires
    proches, mais détectent moins bien partout ailleurs (section 4).

## À faire

- `lancer_sensibilite.sh` tourne depuis le 2026-12-12 à 09 h 46 (`sum_size` 5 à 13, sans passe-haut,
  mailles 32 et 128, zero padding, puis films simulés). Ses résultats auront leur propre rapport.
