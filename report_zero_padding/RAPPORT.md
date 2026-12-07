# Zero padding à la reconstruction

Commande : `commandes.txt`. Exécuté le 2026-12-04.

## Protocole

- Mêmes hologrammes et mêmes réglages que la référence (`report_benchmark/`) : `SIMULATED HOLO/`,
  SUM_OF_VARIANCE, `sum_size` 11, passe-haut 15. Seuils global σ et local MAD, avec K balayé.
- **Seule différence : un zero padding de 512 px de chaque côté** avant la propagation, donc une grille de
  2048 × 2048.
  - On retire d'abord la moyenne de l'hologramme, pour que le zéro représente le fond.
  - Le rayon du passe-haut est doublé (30 px sur 2048), pour couper les mêmes périodes qu'en 1024.
  - Chaque plan est propagé sur la grande grille, puis recadré sur le champ du capteur
    (`volume_module_zero_padding` dans `benchmark.py`).
- HOLOTRACKER ne fait pas de zero padding : ce test dit ce qu'il y gagnerait.

## Résultats

| | global σ sans ZP | global σ avec ZP | local MAD sans ZP | local MAD avec ZP |
|---|---:|---:|---:|---:|
| F1 moyen, K par densité | 0,969 | 0,972 | 0,978 | **0,989** |
| F1 moyen, K unique | 0,954 | 0,958 | 0,970 | **0,983** |
| précision à N = 200 | 0,991 | 0,983 | 0,985 | **0,999** |
| F1 à N = 500 | 0,930 | 0,927 | 0,955 | **0,972** |
| rappel couchées à N = 500 | 0,853 | 0,841 | 0,924 | **0,946** |

Rappel selon la distance au bord (toutes densités, K optimal par densité) :

| distance au bord | < 2 µm | 2–4 | 4–6 | 6–8 | 8–10 | 10–15 | > 20 µm |
|---|---:|---:|---:|---:|---:|---:|---:|
| local MAD sans ZP | 0,81 | 0,88 | 0,89 | 0,92 | 0,93 | 0,95 | 0,98 |
| local MAD avec ZP | **0,90** | **0,95** | **0,96** | **0,96** | **0,97** | 0,96 | 0,98 |
| global σ sans ZP | 0,68 | 0,78 | 0,80 | 0,82 | 0,89 | 0,91 | 0,97 |
| global σ avec ZP | 0,66 | 0,77 | 0,79 | 0,82 | 0,87 | 0,91 | 0,97 |

- **Avec le seuil local MAD, le zero padding améliore nettement la détection :**
  - le F1 gagne 0,011 avec K optimisé et 0,013 avec un K unique ;
  - la précision monte à 0,996–0,999 de N = 50 à 400 ;
  - le rappel à moins de 2 µm du bord passe de 0,81 à 0,90.

  Notre interprétation, non vérifiée : sans zero padding, la reconstruction replie des artefacts près des
  bords. Le seuil local, qui suit le fond maille par maille, les prend pour des objets (fausses
  détections) ou s'élève à leur contact (détections manquées). Il faudrait situer les fausses détections
  pour le confirmer.
- **Avec le seuil global σ, le zero padding ne change presque rien.** Près du bord, ce seuil manque surtout
  les bactéries dont une partie des franges est sortie du capteur. Cette information est perdue, et aucun
  zero padding ne la rend.
- Coût : la propagation passe de 148 à 411 ms par volume, soit environ +0,26 s, de 0,85 à 1,1 s au total.
  La mémoire supplémentaire est faible, puisqu'on propage plan par plan : quelques tableaux 2048² de 32 Mo.

## Conséquence pour l'article et le logiciel

L'argument du plan, « le zero padding est inutile à la reconstruction », est **faux pour le seuil local**.
Deux options :

1. ajouter à Locate un zero padding optionnel, activé par défaut avec le seuil local, et présenter ce
   résultat dans l'article ;
2. ne rien changer au logiciel et écrire que la détection est moins bonne près des bords : rappel de 0,81
   à moins de 2 µm du bord, contre 0,98 au centre.

## Fichiers

`resultats_ss11_hp15_m64x25_zp512_global-sigma_local-MAD/` : mêmes sorties que le benchmark de
référence, dont `rappel_vs_distance_bord.png`.
