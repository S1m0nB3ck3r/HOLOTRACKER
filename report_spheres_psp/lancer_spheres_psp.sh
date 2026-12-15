#!/bin/bash
# Benchmark de detection sur billes de polystyrene (1,9 um, n = 1,58), lance apres la chaine
# report_choix_focus_seuil/lancer_marge_bord.sh. Attend la fin de cette chaine, puis que le GPU
# soit libre (aucun autre calcul, par exemple une simulation lancee a la main).
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
export CUPY_ACCELERATORS=""
S="report_spheres_psp"
PSP="HOLOGRAM_DATA/SIMULATION/SPHERE_PSP"

until [ -f report_choix_focus_seuil/marge_bord_finie.txt ]; do sleep 60; done
until [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 60; done

echo "===== generation de SPHERE_PSP, objets a 20-120 um  $(date)"
python report_benchmark/generer_spheres_psp.py || exit 1

# s = 11: une bille de 1,9 um couvre 1,9 / 0,175 = 11 pixels (s = taille de l'objet)
echo "===== billes, s = 11, 4 seuils  $(date)"
python report_benchmark/benchmark.py --sortie $S --sum-size 11 --simu $PSP
K=$(python -c "import pandas as pd; u = pd.read_csv('$S/resultats_ss11_hp15_m64x25_SPHERE_PSP/K_unique.csv'); print('{:g}'.format(u[u.seuil == 'local MAD'].K.iloc[0]))")
echo "===== billes, s = 11, local MAD K $K (erreurs)  $(date)"
python report_benchmark/benchmark.py --sortie $S --sum-size 11 --simu $PSP --seuils "local MAD" --K $K

# le reglage des bacteries garde tel quel: ce que verrait un utilisateur qui ne change rien
K_BACT=$(python -c "import sys; sys.path.insert(0, 'report_choix_focus_seuil'); import synthese; print('{:g}'.format(synthese.k_unique('SUM_OF_VARIANCE')))")
echo "===== billes, s = 9, local MAD (balayage)  $(date)"
python report_benchmark/benchmark.py --sortie $S --sum-size 9 --simu $PSP --seuils "local MAD"
echo "===== billes, s = 9, local MAD K des bacteries $K_BACT (erreurs)  $(date)"
python report_benchmark/benchmark.py --sortie $S --sum-size 9 --simu $PSP --seuils "local MAD" --K $K_BACT

echo "fin $(date)" > $S/spheres_psp_finie.txt
echo "===== fini $(date)"
