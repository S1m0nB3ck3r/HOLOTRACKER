# FONDS_STRUCTURES

Fonds d'hologramme réels, à multiplier par des hologrammes simulés sans fond (fond = 1). Ils donnent aux
simulations le fond d'un vrai film : motif fixe des poussières et des optiques (13,5 % d'écart-type dans
l'hologramme brut), dérive lente, vibrations lentes. Sans eux, le fond simulé est uniforme.

| Dossier | Source | Images |
|---|---|---|
| `bacteria_1/` | `REEL/bacteria 1` (Film REF) | 100 |
| `bacteria2_1/`, `bacteria2_2/`, `bacteria2_3/` | `REEL/bacteria2/1, 2, 3` (fenêtres de Film REF 2) | 100 chacun |

`fond_<t>.bmp` = médiane temporelle des images brutes t − 10 … t + 10 (21 images, fenêtre raccourcie aux
extrémités), en niveaux de gris bruts (moyenne ≈ 120). La médiane de 21 entiers est un entier : le BMP est exact.
Contrôles dans `fonds.json`.

**Ce que le fond contient :**
- le motif fixe, sa dérive et ses vibrations lentes ;
- **les bactéries immobiles ou presque** : de vrais objets, sans vérité terrain. Le film composé doit être
  divisé par sa propre moyenne temporelle (comme le fait Locate) ; elles s'effacent alors presque, mais leur lent
  déplacement laisse un résidu d'écart-type ≈ 0,008–0,010 (`sigma_fond`). Pour un benchmark, il faudra repérer
  ces objets (Locate sur les fonds seuls) et ne pas compter leurs détections comme fausses.

**Ce que le fond ne contient pas** : les nageuses, et presque tout le bruit des pixels (écart-type de l'image
réelle divisée par son fond : 0,013–0,014, `sigma_reste`). Le bruit est à rajouter par le générateur, au niveau
mesuré : écart-type ≈ 0,011 du fond, un peu corrélé dans l'espace. Voir `report_bruit_reel/RAPPORT.md`.

**Utilisation prévue** : I_composé(t) = I_simulé(t) × fond(t) + bruit, I_simulé sans bruit, de fond 1.

Créé par `report_bruit_reel/creer_fonds_structures.py` (2026-12-16).
