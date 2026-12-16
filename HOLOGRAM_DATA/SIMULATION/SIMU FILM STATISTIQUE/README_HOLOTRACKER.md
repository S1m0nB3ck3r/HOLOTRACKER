# SIMU FILM STATISTIQUE

Films de bacteries simules a trajectoires NOUVELLES, tirees des statistiques de nage du film reel
Film REF 2. Aucune trajectoire reelle n'est rejouee ni deplacee (contrairement a SIMU REPLAY FILM REEL).

| Film | Bacteries par image (mediane) | Concentration | Trajectoires (dont nageuses) |
|---|---|---|---|
| SIMU_STAT_N050 | 52 | 1,6e7 /mL (celle de Film REF 2) | 59 (14) |
| SIMU_STAT_N100 | 95 | 2,8e7 /mL | 101 (17) |
| SIMU_STAT_N200 | 199 | 6,0e7 /mL | 211 (32) |

100 images chacun, 1024 x 1024, BMP 8 bits (fond au gris 120, bruit capteur 0,015).

- **Distance volume-camera 30 um** : le capillaire (parois a 3 et 107 um dans Film REF 2) est place
  a 33-137 um du capteur. Reconstruire avec Locate a partir de 30 um (`--z-start 30` dans
  holotracker_cli.py, volume de 30 a 149,5 um avec 240 plans).
- Modele : 13 % de nageuses (vitesse, virages par salves, persistance, alignement aux parois, tires
  des mesures de Film REF 2), non-nageuses en mouvement brownien isotrope ; bacteries en batonnets
  1,4-1,6 x 0,7-0,9 um, n = 1,354 ; pas de chevauchement. Details : en-tete du generateur et
  report_bacteria_dynamics/RAPPORT.md, section 8.

Chaque dossier : holo_000.bmp ... holo_099.bmp ; verite_terrain.csv (colonnes de HoloTracker Link,
HOLOGRAM NUMBER a partir de 1, positions en metres, Z = distance au capteur, distance volume-camera
comprise ; SWIMMER, TURNING, SPEED, THETA/PHI du batonnet, LENGTH, THICKNESS) ; parametres.json ;
trajectoires.png (verite terrain en XY et XZ).

Genere par Simu-Bacteria-Holograms/SIMU_FILM_REF/generate_film_statistique.py (2026-12-16) :

    python SIMU_FILM_REF/generate_film_statistique.py
