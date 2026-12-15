# Dynamique et mouvement des bactéries des films de référence

*2026-12-11. Résumé des mesures qui ont servi à construire les films simulés de ce dossier. Détails, méthodes et
contrôles : `report_bacteria_dynamics/RAPPORT.md`.*

## Données et méthode

- **Films réels :**
  - `Film REF` : 100 images ;
  - `Film REF 2` : 3000 images.

  Les deux sont filmés dans un capillaire de 100 µm de hauteur.
- **Chaîne de mesure :**
  - HoloTracker Locate (seuil local MAD + CCL) ;
  - Link (rayon 5 µm, mémoire 3, trajectoires d'au moins 20 images) ;
  - retrait des fantômes : re-détections d'une même bactérie à 5,5 µm en Z ;
  - lissage des trajectoires sur ± 3 images.
- **Unités :** µm et **images**. La cadence du film n'est pas connue, et aucune vitesse n'est donnée en µm/s.
- Z est la distance au capteur. Les parois du capillaire, repérées par l'accumulation des bactéries, sont à
  z ≈ 3 et ≈ 107 µm.

## Deux populations

Une trajectoire est classée **nageuse** quand son déplacement est dirigé (terme balistique du MSD) au-delà de ce que
la diffusion explique sur 10 images. Les autres trajectoires sont classées **immobiles** : elles diffusent sur place.

| | Film REF | Film REF 2 |
|---|---|---|
| Bactéries suivies par image | 84 | 76 |
| Part de nageuses (points de trajectoire) | **42 %** | **16 %** |
| Hauteur médiane des trajectoires | 69 µm | 40 µm |

La part de nageuses et la hauteur diffèrent fortement d'un film à l'autre. Ce n'est pas une évolution au cours
de `Film REF 2`, car ces deux grandeurs y restent stables sur les 3000 images : c'est l'état de l'échantillon.

## Comment nagent les nageuses

La nage individuelle est la même dans les deux films.

- **Vitesse :** 0,8 à 1 µm par image en médiane, avec un p10–p90 de 0,5 à 1,1 µm/image dans Film REF.
- **Trajectoires courbes, en boucles :** la direction tourne lentement dans le plan horizontal, de 0,5 à
  0,7°/image en médiane, et jusqu'à 3°/image pour 10 % des nageuses. Le sens de rotation est indifférent :
  la moitié tourne dans un sens, la moitié dans l'autre.
- **Direction persistante :** la diffusion de rotation vaut 0,006 à 0,008 rad²/image, et une nageuse change
  de direction de 12 à 14° en médiane sur 5 images.
- **Changements brusques :** des demi-tours en pleine nage (angle médian 136°), surtout dans `Film REF 2`.
  Dans ce film, 10 % des virages sur 5 images dépassent 111°, contre 37° dans Film REF.
- **Inclinaison du déplacement selon la hauteur :** c'est la direction de la vitesse, pas l'orientation du corps,
  que l'holographie ne mesure pas ici.

  | Distance à la paroi la plus proche | Inclinaison médiane sur Z | Part de déplacements à plus de 60° de Z |
  |---|---|---|
  | moins de 5 µm | 77–82° | 77–89 % |
  | 5 à 10 µm | 66–71° | 61–75 % |
  | plus de 20 µm (milieu) | 54–63° | 42–55 % |

  Des directions tirées au hasard donneraient 60° en médiane et 50 % au-dessus de 60°. **Près des parois, les
  nageuses se déplacent parallèlement à la paroi et s'y accumulent** (piégeage hydrodynamique). **Au milieu
  du capillaire, leurs directions sont quasi quelconques.**
- **Pas de nage dirigée vers les parois :** à toutes les hauteurs, environ la moitié des déplacements va vers la
  paroi la plus proche. Les bactéries montent et descendent autant.

## Les bactéries immobiles

- **Diffusion brownienne :** D_xy ≈ 0,006 à 0,010 µm²/image, soit un déplacement typique de 0,1 à 0,15 µm
  par image et par axe.
- **En Z :** la localisation est moins précise (σ ≈ 0,35 µm, contre 0,06 à 0,11 µm en XY). Le D_z apparent
  (0,02 à 0,03 µm²/image) vient surtout de ce bruit.
- **Accumulation :** beaucoup d'immobiles près des parois, et dans `Film REF 2` vers z ≈ 0 à 6 µm. Ce sont
  peut-être des bactéries collées, ou des artefacts près du capteur : la question n'est pas tranchée.
- **Dérive d'ensemble :** dans Film REF, les immobiles glissent ensemble de 0,05 µm/image selon X. Ce pourrait
  être un léger écoulement.

## Ce que reproduisent les films de ce dossier

- **`replay_*` : les trajectoires réelles, rejouées** aux mêmes positions et aux mêmes images.
  - Seulement les trajectoires d'au moins 100 images sur tout Film REF 2 (seul film simulé).
    Les fantômes (re-détections faibles, 4 à 11 µm plus loin sur l'axe) sont retirés, comme les fragments.
    Il reste 35 à 45 % des trajectoires détectées (voir `README.md`).
  - Elles ont donc la dynamique décrite ci-dessus, y compris le comportement près des parois et les demi-tours.
  - Nageuses : positions légèrement lissées (± 3 images). Leur bâtonnet est aligné sur la vitesse ; c'est une
    hypothèse, pas une mesure.
  - Immobiles : positions de Link sans lissage. Elles gardent le mouvement réel, mais aussi le bruit de
    localisation (en Z, 46 à 98 sauts de plus de 1 µm par film).
- Les films à densité choisie (`film_REF*`, morceaux de trajectoires déplacés) ont été supprimés le 2026-12-11.

## Limites

- **Cadence inconnue :** toutes les grandeurs sont par image.
- **Biais de la mesure :** sur un film simulé, la chaîne de mesure sous-estime l'inclinaison d'environ 7°
  et D_xy d'environ 17 %.
- **Petits effectifs :** Film REF ne compte que 63 nageuses. Les valeurs par tranche de hauteur y reposent
  sur 10 à 30 trajectoires.
