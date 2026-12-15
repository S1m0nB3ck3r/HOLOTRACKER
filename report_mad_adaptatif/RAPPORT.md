# Découpage adaptatif des composantes (méthode de Michel Gross) : testé, non retenu

Scripts :
- `decoupage_adaptatif.py` : la méthode, 300 lignes ;
- `etude_mad_adaptatif.py` : les mesures.

Résultats dans `resultats/`, journal de la version courte dans `journal_version_courte.txt`.
Exécuté le 2026-12-11. Décision le 2026-12-11 : **non retenu dans `code_locate`**.

## La méthode

Le pipeline de référence seuille le volume à K fixe (local MAD, K = 25), puis prend une composante
connexe comme un objet.

La variante reprend chaque composante et la re-seuille à des K croissants. Si elle se scinde en
plusieurs cœurs assez gros, elle est coupée et chaque cœur devient un objet. Le but est de séparer deux
bactéries proches que le seuil fixe a fusionnées.

**Fidélité au code de Michel** (`resultats/verification_michel.txt`), sur un hologramme de N = 100 :
- 0 voxel différent sur 91 895 ;
- mêmes composantes coupées ;
- positions identiques à 10⁻⁴ µm près.

## Résultats, à K de base 25

### Paires (`resultats/paires_rep2_BACTERIA_PAIRS/`)

Part des paires résolues en deux objets bien placés :

| classe | seuil fixe | adaptatif |
|---|---:|---:|
| couchées, axe X | 0,398 | 0,445 |
| couchées, perpendiculaires | 0,195 | 0,271 |
| debout | 0,254 | 0,314 |
| orientations aléatoires | 0,253 | 0,348 |
| **moyenne** | **0,275** | **0,345** (+25 %) |

- Les fusions (un seul objet) baissent d'autant.
- Les témoins à un objet ne sont jamais coupés à tort.
- Les d50 et d90 (distance où la moitié, resp. 90 %, des paires sont résolues) **ne bougent
  presque pas**. Le gain porte sur les distances intermédiaires, pas sur la limite de séparation.
- Le découpage coûte 17 ms par hologramme sur ce jeu peu dense : 0,12 composante coupée sur 2,25.

### Densité (`resultats/densite_3par_N/`, 3 hologrammes par densité)

| | F1 moyen | F1 à N = 500 | temps par hologramme à N = 500 |
|---|---:|---:|---:|
| seuil fixe | 0,970 | 0,952 | 0,29 s |
| adaptatif | 0,971 | 0,955 | 1,00 s |

- Gain de F1 : +0,001 en moyenne, +0,003 à N = 500.
- Le temps croît avec le nombre de composantes à examiner.

### Films simulés (`resultats/films/`, 3 films de 100 images)

| film | IDF1 fixe | IDF1 adaptatif | interruptions fixe | interruptions adaptatif |
|---|---:|---:|---:|---:|
| replay_film_REF_2_0011 | 0,983 | 0,985 | 5 | 2 |
| replay_film_REF_2_1621 | 0,986 | 0,991 | 9 | 5 |
| replay_film_REF_2_2591 | 0,966 | 0,968 | 2 | 1 |

Les interruptions de trajectoire passent de 16 à 8. L'IDF1 gagne de 0,001 à 0,004.

## Décision

**Non retenu.** Le gain est réel mais modeste :
- +25 % de paires résolues ;
- deux fois moins d'interruptions ;
- +0,001 à +0,003 de F1.

En face, le coût est net :
- 300 lignes ;
- une douzaine de réglages internes ;
- un temps multiplié par 3,5 à forte densité.

Le projet privilégie un pipeline simple et lisible (voir `CLAUDE.md`). La méthode est citée dans la
publication comme exemple d'amélioration possible, au prix d'une segmentation plus complexe.
