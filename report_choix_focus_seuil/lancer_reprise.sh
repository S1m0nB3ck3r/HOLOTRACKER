#!/bin/bash
# Reprise du 2026-12-12 apres deux interruptions: paires TENEGRAD et LAPLACIAN, puis sensibilite et films.
cd "$(dirname "$0")/.."
bash report_choix_focus_seuil/lancer_paires.sh TENEGRAD SUM_OF_LAPLACIAN > report_choix_focus_seuil/journal_paires_reprise.txt 2>&1
bash report_choix_focus_seuil/lancer_sensibilite.sh > report_choix_focus_seuil/journal_sensibilite.txt 2>&1
echo "fin $(date)" > report_choix_focus_seuil/reprise_finie.txt
