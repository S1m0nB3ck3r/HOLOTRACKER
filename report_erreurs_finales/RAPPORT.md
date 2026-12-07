# Erreurs de localisation aux réglages finaux

Commande : `commandes.txt`. Exécuté le 2026-12-04.

## Réglages

- Les réglages recommandés, qui sont aussi les défauts du GUI depuis le 2026-12-04 : SUM_OF_VARIANCE,
  `sum_size` 11, passe-haut 15 seul, sans zero padding, seuil local MAD avec **K = 25 fixe** (et non
  optimisé), mailles de 64 × 64 × 25.
- `SIMULATED HOLO/` : N = 10 à 500 bactéries, 10 hologrammes par densité.

## Résultats : 14 484 détections appariées, toutes densités

| axe | moyenne | écart-type | médiane de \|e\| | 95 % de \|e\| sous |
|---|---:|---:|---:|---:|
| X | −0,000 µm | 0,081 µm | 0,030 µm | 0,139 µm |
| Y | −0,001 µm | 0,078 µm | 0,030 µm | 0,134 µm |
| Z | **−0,060 µm** | 0,272 µm | 0,141 µm | 0,500 µm |

- En XY, l'erreur est sans biais. Sa médiane vaut 0,03 µm, soit un sixième du pixel objet (0,175 µm), et
  95 % des détections sont à moins de 0,14 µm.
- En Z, le biais est de −0,06 µm, soit un huitième du pas entre plans (0,5 µm), avec un écart-type de
  0,27 µm. 95 % des détections sont à moins de 0,5 µm, c'est-à-dire un plan.

Détection à K = 25 fixe :

| N | précision | rappel | F1 |
|---:|---:|---:|---:|
| 10 | 1,000 | 1,000 | 1,000 |
| 50 | 0,960 | 0,990 | 0,975 |
| 100 | 0,970 | 0,988 | 0,979 |
| 200 | 0,985 | 0,978 | 0,981 |
| 300 | 0,989 | 0,944 | 0,966 |
| 500 | 0,996 | 0,857 | 0,921 |

## Figure

`resultats_ss11_hp15_m64x25_local-MAD_K25/histogramme_erreurs_XYZ.png` : histogrammes des erreurs en X, Y et Z
(figure finale de la partie validation).
