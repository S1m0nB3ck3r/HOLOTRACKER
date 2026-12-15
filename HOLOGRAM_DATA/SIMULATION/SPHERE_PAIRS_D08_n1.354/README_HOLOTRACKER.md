# SPHERE_PAIRS_D08 — paires de billes de l'épaisseur d'une bactérie

Généré le 2026-12-12 par
`Simu-Bacteria-Holograms/SIMU_SPHERE_PAIRS/generate_sphere_pairs.py --diametre 0.8`.

Même jeu que `SPHERE_PAIRS/` (voir son README pour l'optique, les fichiers et le protocole), à deux
différences près :

- **billes de 0,8 µm de diamètre** (rayon 0,4 µm), l'épaisseur d'une bactérie, indice 1,354 (celui
  des bactéries), milieu 1,33 ;
- **distances centre à centre** : 0,8 (contact) · 1,0 · 1,2 · 1,4 · 1,6 · 1,8 · 2,0 · 2,5 · 3 · 3,5 · 4 ·
  5 · 6 · 7 · 8 · 10 · 12 · 15 · 20 µm (19 valeurs).

7 angles × 19 distances × 10 hologrammes + 10 témoins (`SINGLE/`) = 1 340 hologrammes, ~0,1 s chacun.
**Réduit le 2026-12-15 pour tenir dans git : seule la répétition 0 de chaque cas est gardée
(133 hologrammes, au format .bmp) ; les 10 témoins `SINGLE/` ont été retirés.** Les taux de
résolution sur 10 répétitions publiés dans `report_bacteria_pairs/` ont été mesurés sur le jeu complet.
Signal : |I − 1| max ≈ 0,075 pour une paire, cinq fois le bruit capteur (0,015).

Choisi pour l'article (demande de Simon, 2026-12-12) : une sphère n'a pas d'orientation, la séparation
ne dépend que de d et de α, ce qui est plus simple à interpréter que les paires de bâtonnets de
`BACTERIA_PAIRS/`. Analyse : `report_bacteria_pairs/etude_separation_paires.py --jeux SPHERE_PAIRS_D08`
(résultats dans `report_bacteria_pairs/resultats_K<K>[_<focus>]_billes08/`).
