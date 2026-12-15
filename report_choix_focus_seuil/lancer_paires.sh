#!/bin/bash
# etape 2 de commandes.txt: chaque focus a son K unique local MAD du banc de densite
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
FOCUS="${*:-SUM_OF_VARIANCE SUM_OF_GRADIENT SUM_OF_INTENSITY TENEGRAD SUM_OF_LAPLACIAN}"
for f in $FOCUS; do
  K=$(python -c "import sys; sys.path.insert(0, 'report_choix_focus_seuil'); \
import synthese; print('{:g}'.format(synthese.k_unique('$f')))")
  echo "===== $f  K = $K  $(date)"
  python report_bacteria_pairs/etude_separation_paires.py --jeux BACTERIA_PAIRS \
      --repetitions 3 --focus $f --K $K
done
echo "===== fini $(date)"
