#!/bin/bash
# Meilleurs reglages de localisation (critere de focus, K du seuil local MAD, filtre passe-bas)
# sur les 10 premiers hologrammes de chaque N:
#   - bacteries: films SIMU FILM STATISTIQUE (N = 50, 100, 200; distance volume-camera 30 um,
#     volume reconstruit de 30 a 149,5 um), sum_size 9 (bacterie de 1,5 um / 0,175 um)
#   - billes: SPHERE_PSP (N = 10 ... 500; objets a 20-120 um), sum_size 11 (bille de 1,9 um)
# Filtre passe-haut toujours de 15 pixels. Passe-bas: aucun (0), NA 0,9 (244 pixels), 150 pixels.
# Chaque (jeu, passe-bas, focus) balaye la grille de K de benchmark.py.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
S="report_meilleurs_reglages"
for PB in 0 244 150; do
  for F in SUM_OF_VARIANCE TENEGRAD SUM_OF_GRADIENT SUM_OF_LAPLACIAN SUM_OF_INTENSITY; do
    echo "===== bacteries, passe-bas $PB, $F  $(date)"
    python report_benchmark/benchmark.py --sortie $S --sum-size 9 --seuils "local MAD" \
        --simu "HOLOGRAM_DATA/SIMULATION/SIMU FILM STATISTIQUE" --z-debut 30 --hologrammes 10 \
        --focus $F --passe-bas $PB || exit 1
  done
done
for PB in 0 244 150; do
  for F in SUM_OF_VARIANCE TENEGRAD SUM_OF_GRADIENT SUM_OF_LAPLACIAN SUM_OF_INTENSITY; do
    echo "===== billes, passe-bas $PB, $F  $(date)"
    python report_benchmark/benchmark.py --sortie $S --sum-size 11 --seuils "local MAD" \
        --simu "HOLOGRAM_DATA/SIMULATION/SPHERE_PSP" --hologrammes 10 \
        --focus $F --passe-bas $PB || exit 1
  done
done
echo "fin $(date)" > $S/balayage_fini.txt
echo "===== fini $(date)"
