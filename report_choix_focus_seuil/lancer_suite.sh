#!/bin/bash
# SUM_OF_VARIANCE (4 seuils) sur les simulations actuelles, erreurs a K = 25, puis les paires
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
echo "===== SUM_OF_VARIANCE 4 seuils  $(date)"
python report_benchmark/benchmark.py --sortie report_choix_focus_seuil --sum-size 9
echo "===== SUM_OF_VARIANCE local MAD K 25  $(date)"
python report_benchmark/benchmark.py --sortie report_choix_focus_seuil --sum-size 9 \
    --seuils "local MAD" --K 25
bash report_choix_focus_seuil/lancer_paires.sh
