#!/bin/bash
# etape 1 de commandes.txt
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
for f in SUM_OF_GRADIENT SUM_OF_INTENSITY TENEGRAD SUM_OF_LAPLACIAN; do
  echo "===== $f  $(date)"
  python report_benchmark/benchmark.py --sortie report_choix_focus_seuil --sum-size 9 \
      --focus $f --seuils "global sigma" "global MAD" "local MAD"
done
echo "===== fini $(date)"
