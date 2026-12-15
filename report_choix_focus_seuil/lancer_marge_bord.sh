#!/bin/bash
# Passage du 2026-12-12: scores hors d'une bande de 10 um le long des bords, paires de billes
# de 0,8 um (epaisseur d'une bacterie), carte de validite BPM-Mie avec le masque des jeux.
cd "$(dirname "$0")/.."
H="$(pwd)"
export PYTHONIOENCODING=utf-8
export CUPY_ACCELERATORS=""
F="report_choix_focus_seuil"
k_unique() {
  python -c "import sys; sys.path.insert(0, '$F'); import synthese; print('{:g}'.format(synthese.k_unique('$1')))"
}

echo "===== paires de billes de 0,8 um  $(date)"
(cd ../Simu-Bacteria-Holograms && python SIMU_SPHERE_PAIRS/generate_sphere_pairs.py --diametre 0.8 \
    --output "$H/HOLOGRAM_DATA/SIMULATION/SPHERE_PAIRS_D08")

echo "===== SUM_OF_VARIANCE 4 seuils  $(date)"
python report_benchmark/benchmark.py --sortie $F --sum-size 9
K=$(k_unique SUM_OF_VARIANCE)
echo "===== SUM_OF_VARIANCE local MAD K $K  $(date)"
python report_benchmark/benchmark.py --sortie $F --sum-size 9 --seuils "local MAD" --K $K

for f in SUM_OF_GRADIENT SUM_OF_INTENSITY TENEGRAD SUM_OF_LAPLACIAN; do
  echo "===== $f  $(date)"
  python report_benchmark/benchmark.py --sortie $F --sum-size 9 \
      --focus $f --seuils "global sigma" "global MAD" "local MAD"
done

for f in SUM_OF_VARIANCE SUM_OF_GRADIENT SUM_OF_INTENSITY TENEGRAD SUM_OF_LAPLACIAN; do
  K=$(k_unique $f)
  echo "===== paires de billes 0,8 um, $f  K = $K  $(date)"
  python report_bacteria_pairs/etude_separation_paires.py --jeux SPHERE_PAIRS_D08 --focus $f --K $K
done

mkdir -p $F/sensibilite
for args in "--sum-size 9 --passe-haut 0" "--sum-size 5" "--sum-size 7" "--sum-size 11" \
            "--sum-size 13" "--sum-size 9 --maille 32 25" "--sum-size 9 --maille 128 25" \
            "--sum-size 9 --zero-padding 512"; do
  echo "===== sensibilite $args  $(date)"
  python report_benchmark/benchmark.py --sortie $F/sensibilite --seuils "local MAD" $args
done

echo "===== carte de validite BPM-Mie, masque 4 x 4  $(date)"
python report_mie/carte_validite_bpm.py
echo "fin $(date)" > $F/marge_bord_finie.txt
echo "===== fini $(date)"
