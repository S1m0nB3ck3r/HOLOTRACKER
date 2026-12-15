#!/bin/bash
# Sensibilite du pipeline retenu (SUM_OF_VARIANCE, local MAD), sur les simulations actuelles,
# puis validation du suivi sur les trois films rejoues. Un parametre change a la fois.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
mkdir -p report_choix_focus_seuil/sensibilite
for args in "--sum-size 9 --passe-haut 0" "--sum-size 5" "--sum-size 7" "--sum-size 11" \
            "--sum-size 13" "--sum-size 9 --maille 32 25" "--sum-size 9 --maille 128 25" \
            "--sum-size 9 --zero-padding 512"; do
  echo "===== $args  $(date)"
  python report_benchmark/benchmark.py --sortie report_choix_focus_seuil/sensibilite \
      --seuils "local MAD" $args
done
echo "===== suivi des films simules  $(date)"
python report_suivi_films_simules/validation_suivi.py --localiser
echo "===== fini $(date)"
