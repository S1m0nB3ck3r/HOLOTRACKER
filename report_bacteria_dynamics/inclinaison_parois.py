"""
Inclinaison du deplacement des nageuses selon la distance a la paroi la plus proche du capillaire.

Entree: un ou plusieurs dossiers de resultats de dynamique_bacteries.py (trajectoires_lissees.csv,
par_trajectoire.csv). Points de nage: nageuses, vitesse lissee > 0,4 um/image. Inclinaison = angle
entre la vitesse et l'axe Z, de 0 (vertical) a 90 deg (horizontal) ; ce n'est pas l'orientation du
corps. Parois: Z_BAS et Z_HAUT (accumulation des bacteries dans Film REF et Film REF 2, capillaire de
100 um). "Vers la paroi": la composante verticale de la vitesse va vers la paroi la plus proche.
Repere: des directions isotropes donnent une mediane de 60 deg et 50 % au-dessus de 60 deg.

  python report_bacteria_dynamics/inclinaison_parois.py report_bacteria_dynamics/resultats_film_REF ...

Ecrit inclinaison_parois.csv dans chaque dossier et affiche le tableau.
"""
import argparse
import os

import numpy as np
import pandas as pd

Z_BAS, Z_HAUT = 3.0, 107.0
V_MIN = 0.4
TRANCHES = [(-5, 5), (5, 10), (10, 20), (20, 35), (35, 60)]


def tableau(resultats):
    par = pd.read_csv(os.path.join(resultats, "par_trajectoire.csv"))
    L = pd.read_csv(os.path.join(resultats, "trajectoires_lissees.csv")).dropna()
    L = L[L.traj.isin(par.traj[par.nageuse])].copy()
    L["s"] = np.sqrt(L.vx ** 2 + L.vy ** 2 + L.vz ** 2)
    L = L[L.s > V_MIN]
    L["incl"] = np.degrees(np.arctan2(np.hypot(L.vx, L.vy), np.abs(L.vz)))
    L["dist"] = np.minimum(L.z - Z_BAS, Z_HAUT - L.z)
    L["vers"] = np.where(L.z < (Z_BAS + Z_HAUT) / 2, -1, 1) * L.vz
    lignes = []
    for a, b in TRANCHES:
        g = L[(L.dist >= a) & (L.dist < b)]
        lignes.append(dict(distance_um=f"{a}-{b}", points=len(g), trajectoires=g.traj.nunique(),
                           inclinaison_mediane_deg=g.incl.median(), part_au_dela_60deg=(g.incl > 60).mean(),
                           part_vers_paroi=(g.vers > 0).mean(), v_vers_paroi_sur_v=(g.vers / g.s).mean()))
    t = pd.DataFrame(lignes)
    t.to_csv(os.path.join(resultats, "inclinaison_parois.csv"), index=False)
    return t, L.traj.nunique()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("resultats", nargs="+")
    for r in ap.parse_args().resultats:
        t, n = tableau(r)
        print(f"{os.path.basename(os.path.normpath(r))} ({n} nageuses)")
        print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
