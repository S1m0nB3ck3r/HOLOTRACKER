"""Styles des courbes des etudes (report_*), lisibles imprimes en noir et blanc.

Les figures de la publication sont imprimees en niveaux de gris : la couleur seule ne
distingue pas deux courbes. Chaque serie a donc, en plus de sa couleur, son propre trace
(plein, tirets, pointilles...) et son propre marqueur (rond, carre, triangle...).

Un meme seuil ou un meme critere de focus garde le meme style dans toutes les figures. Le
reglage retenu par le GUI (seuil local MAD, focus SUM_OF_VARIANCE) est en noir et trait plein,
pour qu'on le repere d'un coup d'oeil.

Utilisation :
    import style_figures as sf
    ax.plot(x, y, label=s, **sf.STYLE_SEUILS[s])
    ax.plot(x, y, **sf.style_serie(i))          # i-eme courbe d'une serie quelconque

License: GNU General Public License v3.0
"""

# traits distincts, du plus visible au moins visible
TRAITS = ("-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1)))
MARQUEURS = ("o", "s", "^", "v", "D", "P", "X", "*")
# couleurs de luminosites differentes, pour qu'elles donnent aussi des gris differents
COULEURS = ("#000000", "#1f5fbf", "#e07b00", "#2e9e5b", "#b2367f", "#7f7f7f")

STYLE_SEUILS = {
    "local MAD":    dict(color="#000000", linestyle="-",  marker="D"),
    "local sigma":  dict(color="#e07b00", linestyle="-.", marker="s"),
    "global sigma": dict(color="#1f5fbf", linestyle="--", marker="o"),
    "global MAD":   dict(color="#2e9e5b", linestyle=":",  marker="^"),
}

STYLE_FOCUS = {
    "SUM_OF_VARIANCE":  dict(color="#000000", linestyle="-",  marker="D"),
    "SUM_OF_GRADIENT":  dict(color="#1f5fbf", linestyle="--", marker="o"),
    "TENEGRAD":         dict(color="#b2367f", linestyle="-.", marker="s"),
    "SUM_OF_INTENSITY": dict(color="#e07b00", linestyle=":",  marker="v"),
    "SUM_OF_LAPLACIAN": dict(color="#7f7f7f", linestyle=TRAITS[4], marker="^"),
}


# libelles des figures, en anglais comme la publication (les cles restent celles du code)
NOMS_SEUILS = {
    "local MAD": "local MAD",
    "local sigma": r"local $\mu$, $\sigma$",
    "global sigma": r"global $\mu$, $\sigma$",
    "global MAD": "global MAD",
}
NOMS_FOCUS = {
    "SUM_OF_VARIANCE": "variance",
    "SUM_OF_GRADIENT": "gradient",
    "TENEGRAD": "Tenengrad",
    "SUM_OF_INTENSITY": "intensity",
    "SUM_OF_LAPLACIAN": "Laplacian",
}
NOMS_CLASSES = {
    "couchees_perpendiculaires": "lying along Y (side by side)",
    "couchees_axe_X": "lying along X",
    "debout": "standing (along Z)",
    "aleatoires": "random orientations",
    "billes": "2 µm beads",
    "billes_08": "0.8 µm beads",
}


def style_serie(i):
    """Style de la i-eme courbe d'une serie sans style attitre (densites, classes, angles)."""
    return dict(color=COULEURS[i % len(COULEURS)], linestyle=TRAITS[i % len(TRAITS)],
                marker=MARQUEURS[i % len(MARQUEURS)])


def creux(style):
    """Le meme style avec un marqueur creux, pour une variante de la meme serie."""
    return dict(style, markerfacecolor="white", markeredgecolor=style["color"])
