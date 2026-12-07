# Fenêtre du critère de focus (sum_size)

Commandes : `commandes.txt`. Script de synthèse : `comparaison_sum_size.py`. Exécuté le 2026-12-04.

## Réglages

- `SIMULATED HOLO/BACTERIA` : pixel caméra de 7 µm, ×40 (0,175 µm au plan objet), N = 10 à 500 bactéries,
  10 hologrammes par densité.
- SUM_OF_VARIANCE, passe-haut 15, sans zero padding.
- Seuil global σ seulement. K est balayé de 2,5 à 250, puis optimisé pour chaque densité ; on retient aussi le
  meilleur K unique.
- sum_size = 5, 7, 9, 11, 13, 15 et 17 pixels, soit 0,9 à 3,0 µm.

Erreur de localisation : l'**erreur quadratique moyenne** (RMSE), √⟨e²⟩ = √(biais² + écart-type²), qui donne en
un nombre l'erreur typique d'une détection, biais compris. En XY, c'est la RMSE par axe latéral,
√((RMSE_x² + RMSE_y²)/2). Elle porte sur toutes les détections appariées, toutes densités confondues : chaque
densité pèse donc selon son nombre de détections, et les fortes densités dominent.

## Résultats

| sum_size | fenêtre (µm) | F1, K par densité | F1, K unique | K unique | rappel couchées | RMSE XY (µm) | RMSE Z (µm) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 0,9 | 0,950 | 0,925 | 19,4 | 0,918 | 0,089 | 0,261 |
| 7 | 1,2 | 0,965 | 0,947 | 19,4 | 0,942 | 0,080 | 0,271 |
| **9** | **1,6** | **0,969** | 0,952 | 15,0 | 0,939 | **0,073** | 0,274 |
| 11 | 1,9 | **0,969** | **0,954** | 11,6 | **0,942** | 0,084 | 0,317 |
| 13 | 2,3 | 0,965 | 0,947 | 11,6 | 0,930 | 0,105 | 0,354 |
| 15 | 2,6 | 0,961 | 0,941 | 9,0 | 0,924 | 0,125 | 0,382 |
| 17 | 3,0 | 0,954 | 0,934 | 9,0 | 0,904 | 0,145 | 0,373 |

- **La détection est optimale à 9 et 11 px**, à égalité. L'écart de F1 entre les deux est plus petit que
  l'incertitude (+0,002 ± 0,003 avec un K unique, mesuré hologramme par hologramme). Le F1 baisse de part et
  d'autre de ces valeurs :
  - une fenêtre plus petite suit le bruit ;
  - une fenêtre plus grande mêle deux bactéries voisines et dilue le signal d'une bactérie couchée. À 17 px
    et N = 500, on ne retrouve que 76 % des couchées.
- **La localisation est la meilleure à 9 px.**
  - RMSE XY minimale à 9 px : 0,073 µm, contre 0,084 µm à 11 px et 0,145 µm à 17 px.
  - RMSE Z : stable de 5 à 9 px (0,26 à 0,27 µm), puis elle augmente : 0,32 µm à 11 px, 0,37 µm à 17 px.
- L'écart se creuse avec la densité. À N = 10, toutes les fenêtres se valent.

**Conclusion pour l'article :** la fenêtre a été testée de 5 à 17 px. **9 px**, soit 1,6 µm, la taille d'une
bactérie sur l'image avec un pixel de 7 µm et un grossissement ×40, donne un F1 maximal et la plus faible erreur
de localisation. C'est la valeur retenue, et le défaut du logiciel depuis le 2026-12-04.

## Figures

- `sum_size_detection.png` : F1 moyen (K par densité et K unique), F1 par densité, rappel des couchées.
- `sum_size_erreurs.png` : RMSE en XY et en Z selon sum_size, par densité et toutes densités confondues.
