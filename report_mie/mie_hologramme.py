# -*- coding: utf-8 -*-

"""
Filename: mie_hologramme.py

Description:
Hologramme exact d'une sphere unique par la theorie de Lorenz-Mie, pour valider le simulateur
BPM (multislice) de Simu-Bacteria-Holograms.

Geometrie: onde plane d'amplitude 1, polarisee selon x, qui se propage selon +z dans le milieu
d'indice n_m. La sphere (rayon a, indice n_s) est a l'origine. L'hologramme est l'intensite du
champ total dans le plan z = zc > 0, en aval de la sphere, sur une grille de pas dx (le pixel
au plan objet):

    I(x, y) = | x e^{i k zc} + E_s(x, y, zc) |^2          (intensite incidente = 1)

Le champ diffuse E_s est la serie de Lorenz-Mie (Bohren & Huffman, "Absorption and Scattering
of Light by Small Particles", 1983, eq. 4.45 a 4.53), convention e^{-i w t}:

    E_s = sum_n E_n ( i a_n N_e1n - b_n M_o1n ),   E_n = i^n (2n+1) / (n(n+1))

avec les harmoniques spheriques vectorielles construites sur la fonction de Hankel spherique
h_n = j_n + i y_n, et les coefficients a_n, b_n de la sphere:

    a_n = [m psi_n(mx) psi_n'(x) - psi_n(x) psi_n'(mx)] / [m psi_n(mx) xi_n'(x) - xi_n(x) psi_n'(mx)]
    b_n = [psi_n(mx) psi_n'(x) - m psi_n(x) psi_n'(mx)] / [psi_n(mx) xi_n'(x) - m xi_n(x) psi_n'(mx)]

    x = k a (parametre de taille), m = n_s / n_m, psi_n(z) = z j_n(z), xi_n(z) = z h_n(z).

La BPM du simulateur est scalaire: on rend donc aussi la version "scalaire" de l'hologramme,
|e^{i k zc} + E_s,x|^2, qui ne garde que la composante du champ diffuse parallele a la
polarisation incidente. L'ecart entre les deux mesure ce que la BPM neglige par construction.

Verifications (lancer ce fichier):
  - theoreme optique: pour une sphere non absorbante, Q_ext = Q_sca ;
  - limite de Rayleigh: pour x << 1, a_1 ~ -i (2/3) x^3 (m^2 - 1) / (m^2 + 2) ;
  - champ lointain vers l'avant: E_s,x * (-i k r) e^{-i k r} tend vers S(0) = 1/2 sum (2n+1)(a_n + b_n).

Usage:
    python report_mie/mie_hologramme.py           (verifications)

Author: Simon BECKER
License: GNU General Public License v3.0
"""

import numpy as np
from scipy.special import spherical_jn, spherical_yn


def nombre_de_termes(x):
    """Critere de Wiscombe (1980): nombre de termes de la serie pour un parametre de taille x."""
    return int(np.ceil(x + 4.0 * x ** (1.0 / 3.0) + 2.0))


def coefficients_mie(x, m, n_max):
    """Coefficients a_n, b_n (n = 1 .. n_max) d'une sphere homogene."""
    n = np.arange(1, n_max + 1)
    mx = m * x
    j_x, dj_x = spherical_jn(n, x), spherical_jn(n, x, derivative=True)
    y_x, dy_x = spherical_yn(n, x), spherical_yn(n, x, derivative=True)
    j_mx, dj_mx = spherical_jn(n, mx), spherical_jn(n, mx, derivative=True)

    psi_x, dpsi_x = x * j_x, j_x + x * dj_x
    psi_mx, dpsi_mx = mx * j_mx, j_mx + mx * dj_mx
    h_x, dh_x = j_x + 1j * y_x, dj_x + 1j * dy_x
    xi_x, dxi_x = x * h_x, h_x + x * dh_x

    a = (m * psi_mx * dpsi_x - psi_x * dpsi_mx) / (m * psi_mx * dxi_x - xi_x * dpsi_mx)
    b = (psi_mx * dpsi_x - m * psi_x * dpsi_mx) / (psi_mx * dxi_x - m * xi_x * dpsi_mx)
    return a, b


def champ_diffuse(X, Y, zc, rayon, n_sphere, n_milieu, longueur_onde):
    """Champ diffuse (Ex, Ey, Ez) dans le plan z = zc, aux points (X, Y) relatifs a la sphere.

    Toutes les longueurs en metres. longueur_onde est dans le vide.
    """
    k = 2.0 * np.pi * n_milieu / longueur_onde
    x = k * rayon
    m = n_sphere / n_milieu
    n_max = nombre_de_termes(x)
    a, b = coefficients_mie(x, m, n_max)

    r = np.sqrt(X ** 2 + Y ** 2 + zc ** 2)
    mu = zc / r                                  # cos(theta)
    sin_t = np.sqrt(X ** 2 + Y ** 2) / r
    phi = np.arctan2(Y, X)
    cos_p, sin_p = np.cos(phi), np.sin(phi)
    rho = k * r

    E_r = np.zeros(X.shape, dtype=complex)
    E_t = np.zeros(X.shape, dtype=complex)
    E_p = np.zeros(X.shape, dtype=complex)
    pi_avant, pi_n = np.zeros_like(mu), np.ones_like(mu)      # pi_0 = 0, pi_1 = 1
    for n in range(1, n_max + 1):
        if n > 1:                                # recurrence de pi_n
            pi_avant, pi_n = pi_n, ((2 * n - 1) * mu * pi_n - n * pi_avant) / (n - 1)
        tau_n = n * mu * pi_n - (n + 1) * pi_avant
        h = spherical_jn(n, rho) + 1j * spherical_yn(n, rho)
        dh = spherical_jn(n, rho, derivative=True) + 1j * spherical_yn(n, rho, derivative=True)
        d_rho_h = h / rho + dh                   # [rho h_n(rho)]' / rho
        E_n = 1j ** n * (2 * n + 1) / (n * (n + 1))
        an, bn = a[n - 1], b[n - 1]
        E_r += E_n * 1j * an * cos_p * n * (n + 1) * sin_t * pi_n * h / rho
        E_t += E_n * (1j * an * cos_p * tau_n * d_rho_h - bn * cos_p * pi_n * h)
        E_p += E_n * (-1j * an * sin_p * pi_n * d_rho_h + bn * sin_p * tau_n * h)

    # base spherique -> cartesienne
    Ex = E_r * sin_t * cos_p + E_t * mu * cos_p - E_p * sin_p
    Ey = E_r * sin_t * sin_p + E_t * mu * sin_p + E_p * cos_p
    Ez = E_r * mu - E_t * sin_t
    return Ex, Ey, Ez


def hologramme_mie(x0, y0, zc, rayon, n_sphere, n_milieu, longueur_onde, dx, taille):
    """Hologrammes vectoriel et scalaire (taille x taille pixels), normalises par l'incident.

    La sphere est a (x0, y0), a la distance zc en amont du plan de l'hologramme. Le pixel
    (ligne i, colonne j) est au point x = j dx, y = i dx, comme dans HOLOTRACKER et dans le
    simulateur BPM.
    """
    j, i = np.meshgrid(np.arange(taille), np.arange(taille))
    X, Y = j * dx - x0, i * dx - y0
    Ex, Ey, Ez = champ_diffuse(X, Y, zc, rayon, n_sphere, n_milieu, longueur_onde)
    k = 2.0 * np.pi * n_milieu / longueur_onde
    incident = np.exp(1j * k * zc)
    vectoriel = np.abs(incident + Ex) ** 2 + np.abs(Ey) ** 2 + np.abs(Ez) ** 2
    scalaire = np.abs(incident + Ex) ** 2
    return vectoriel.astype(np.float32), scalaire.astype(np.float32)


# --- verifications --------------------------------------------------------------------------
def verifications():
    ok = True

    # 1. theoreme optique, sphere de polystyrene de 1,9 um dans l'eau a 660 nm
    k = 2 * np.pi * 1.33 / 660e-9
    x, m = k * 0.95e-6, 1.58 / 1.33
    a, b = coefficients_mie(x, m, nombre_de_termes(x))
    n = np.arange(1, len(a) + 1)
    q_ext = 2 / x ** 2 * np.sum((2 * n + 1) * (a + b).real)
    q_sca = 2 / x ** 2 * np.sum((2 * n + 1) * (np.abs(a) ** 2 + np.abs(b) ** 2))
    ecart = abs(q_ext - q_sca) / q_ext
    print("theoreme optique   x = {:.2f}, m = {:.3f}, {} termes: Q_ext = {:.5f}, Q_sca = {:.5f},"
          " ecart relatif {:.1e}".format(x, m, len(a), q_ext, q_sca, ecart))
    ok &= ecart < 1e-8

    # 2. limite de Rayleigh
    x_r = 1e-3
    a_r, _ = coefficients_mie(x_r, m, 3)
    attendu = -1j * 2 / 3 * x_r ** 3 * (m ** 2 - 1) / (m ** 2 + 2)
    ecart_r = abs(a_r[0] - attendu) / abs(attendu)
    print("limite de Rayleigh x = 1e-3: a_1 = {:.4e}, attendu {:.4e}, ecart relatif {:.1e}".format(
        a_r[0], attendu, ecart_r))
    ok &= ecart_r < 1e-3

    # 3. champ lointain vers l'avant: amplitude de diffusion S(0)
    s0 = 0.5 * np.sum((2 * n + 1) * (a + b))
    zc = 5e-3                                    # 5 mm, loin de la sphere
    Ex, _, _ = champ_diffuse(np.array([0.0]), np.array([0.0]), zc, 0.95e-6, 1.58, 1.33, 660e-9)
    s0_mesure = Ex[0] * (-1j * k * zc) * np.exp(-1j * k * zc)
    ecart_s = abs(s0_mesure - s0) / abs(s0)
    print("champ lointain     S(0) = {:.4f}, mesure {:.4f}, ecart relatif {:.1e}".format(
        s0, s0_mesure, ecart_s))
    ok &= ecart_s < 1e-3

    print("SUCCES" if ok else "ECHEC")
    return ok


if __name__ == "__main__":
    verifications()
