# Filtre passe-haut : avec et sans

Commande : `commandes.txt`. Exécuté le 2026-12-04.

## Protocole

- Mêmes hologrammes et mêmes réglages que la référence (`report_benchmark/`) : SUM_OF_VARIANCE,
  `sum_size` 11, sans zero padding. Seuils global σ et local MAD, avec K balayé.
- **Seule différence : aucun filtre spectral** (`--passe-haut 0`). La composante continue de l'hologramme
  est donc conservée, et le volume est celui du module |1 + u|.

## Résultats

| | global σ, passe-haut 15 | global σ, sans filtre | local MAD, passe-haut 15 | local MAD, sans filtre |
|---|---:|---:|---:|---:|
| F1 moyen, K par densité | 0,969 | **0,653** | 0,978 | **0,677** |
| F1 moyen, K unique | 0,954 | 0,589 | 0,970 | 0,652 |
| précision (de N = 10 à 500) | 0,97–1,00 | 0,47–0,59 | 0,97–1,00 | 0,51–0,56 |
| rappel à N = 500 | 0,893 | 0,760 | 0,943 | 0,754 |
| écart-type de l'erreur en Z | 0,14–0,35 µm | **1,9–2,2 µm** | 0,13–0,37 µm | **1,9–2,1 µm** |
| rappel à moins de 2 µm du bord | 0,68 | 0,48 | 0,81 | 0,70 |

- **Sans passe-haut, le pipeline ne fonctionne plus.** Près d'une détection sur deux est fausse
  (précision d'environ 0,5), même à N = 10 où aucune bactérie ne se superpose. L'erreur en Z est multipliée
  par dix.
- Le passe-haut retire la composante continue et les variations lentes de l'éclairage, avec des périodes
  supérieures à 179 µm / 15 ≈ 12 µm. Sans lui, le critère de focus répond aux variations lentes du module
  et à la figure d'interférence entre le fond et l'image jumelle, et non aux seules bactéries.

## Conséquence pour l'article

Le passe-haut est indispensable : la précision passe d'environ 0,5 à 0,97–1,00 et l'erreur en Z de 2 µm à
0,1–0,4 µm. Le passe-bas, lui, est abandonné. Cela répond à R2.10.
