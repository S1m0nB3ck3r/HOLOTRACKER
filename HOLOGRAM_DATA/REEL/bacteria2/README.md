# bacteria2 (« Film REF 2 ») : trois fenêtres de 100 images

Le film d'origine compte 3000 hologrammes (`manipe1.859adkpe.000000.bmp` à `002999.bmp`).
Pour que le jeu tienne dans git, on ne garde que les trois fenêtres rejouées en simulation
dans `HOLOGRAM_DATA/SIMULATION/REPLAY FILM REF/` (choisies par
`report_bacteria_dynamics/choisir_fenetres.py`, voir `resultats_film_REF_2/fenetres_choisies.json`) :

| Dossier | HOLOGRAM NUMBER (Locate, à partir de 1) | Fichiers | Film simulé correspondant |
|---|---|---|---|
| `fenetre_0011/` | 11–110 | `000010` à `000109` | `replay_film_REF_2_0011` |
| `fenetre_1621/` | 1621–1720 | `001620` à `001719` | `replay_film_REF_2_1621` |
| `fenetre_2591/` | 2591–2690 | `002590` à `002689` | `replay_film_REF_2_2591` |

Chaque fenêtre est un film à part entière : on la traite seule (Locate puis Link), pour que
Link ne relie pas de trajectoires par-dessus les sauts entre fenêtres.

**L'hologramme moyen `mean/` de chaque fenêtre est celui du film complet** (moyenne des 3000
images), copié à l'identique dans les trois dossiers. Ne pas le recalculer : sur 100 images,
la moyenne garderait l'empreinte des bactéries peu mobiles.

Les résultats sur le film complet restent disponibles :
- `RESULT_20261211_174033.csv` (ici) : localisation du GUI sur les 3000 images ;
- `report_bacteria_dynamics/resultats_film_REF_2/` : localisation, suivi et dynamique.

Réduction faite le 2026-12-15 ; les 2700 autres images ont été supprimées.
