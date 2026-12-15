# Résultats sans marge au bord (2026-12-11/12)

Premier passage du benchmark de densité, du choix du focus et de la sensibilité, où les scores
portaient sur **toute** l'image, bords compris. Remplacé le 2026-12-12 par un passage qui exclut
une bande de 10 µm le long des quatre bords (`report_benchmark/benchmark.py --marge-bord`), à la
demande de Simon : sans zero padding, les objets du bord sont mal détectés (rappel 0,8 à 1 µm du
bord), et l'article ne fait pas de zero padding. Gardé pour mémoire, et pour le zero padding :
sur toute l'image, 512 px de zero padding faisaient passer le F1 moyen de 0,976 à 0,991.
