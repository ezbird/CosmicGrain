#!/usr/bin/env python3
"""Thermal sputtering erosion rate da/dt for graphite (C) vs silicate, Tielens+94 yield formula as used by
Nozawa+06 (astro-ph/0605193, Sec. 4 / Eq. 22 family). Projectiles H, He, C, N, O at solar abundance, Maxwellian.
Material parameters (U0, K, rho, atom mass/charge) are U0, Zd, Md, K VERIFIED against Nozawa+06 Table 4 and Eqs. 11-18, 22 (12-15); rho and m_sp approximate.
Check: Nozawa+06 quote the high-T plateau as ~1e-6 um/yr per cm^-3 (within x3 across species).
  python3 scripts/nozawa_sputter_ratio.py
"""
import numpy as np
from scipy.integrate import quad
e2 = (4.8032e-10) ** 2; a0 = 0.529e-8; amu = 1.6605e-24; kB = 1.3807e-16; eV = 1.602e-12
proj = [("H", 1.008, 1, 1.0), ("He", 4.003, 2, 0.1), ("C", 12.01, 6, 2.7e-4), ("N", 14.01, 7, 6.8e-5), ("O", 16.0, 8, 4.9e-4)]
# name: (m_d amu = mean atomic mass of target, Z_d mean, U0 eV, K, rho g/cc, m_sp amu = mean sputtered atom mass)
mats = {"graphite C": (12.0, 6, 4.0, 0.61, 2.26, 12.01),
        "MgSiO3 (enstatite)": (20.0, 10, 6.0, 0.1, 3.20, 20.08),
        "Mg2SiO4 (forsterite)": (20.0, 10, 5.8, 0.1, 3.22, 20.10)}
def yield_(E, mi, Zi, md, Zd, U0, K):          # E in erg, normal incidence -> x2 for angle average (Tielens+94)
    asc = 0.885 * a0 / np.sqrt(Zi ** (2 / 3) + Zd ** (2 / 3))
    eps = md / (mi + md) * asc * E / (Zi * Zd * e2)
    sn = 3.441 * np.sqrt(eps) * np.log(eps + 2.718) / (1 + 6.35 * np.sqrt(eps) + eps * (-1.708 + 6.882 * np.sqrt(eps)))
    Sn = 4 * np.pi * asc * Zi * Zd * e2 * mi / (mi + md) * sn
    mu = md / mi
    alpha = 0.2 if mu <= 0.5 else (0.1 / mu + 0.25 * (mu - 0.5) ** 2 if mu <= 1 else 0.3 * (mu - 0.6) ** (2 / 3))
    g = 4 * mi * md / (mi + md) ** 2
    Eth = U0 * eV / (g * (1 - g)) if mi / md <= 0.3 else 8 * U0 * eV * (mi / md) ** (1 / 3)
    if E <= Eth: return 0.0
    return 2 * 4.2e14 * Sn / (U0 * eV) * alpha / (K * mu + 1) * (1 - (Eth / E) ** (2 / 3)) * (1 - Eth / E) ** 2
def dadt(T, mat):   # um/yr per n_H (cm^-3)
    md, Zd, U0, K, rho, msp = mat; tot = 0
    for _, mi, Zi, A in proj:
        m = mi * amu
        f = lambda x: yield_(x * kB * T, mi, Zi, md, Zd, U0, K) * x * np.exp(-x)  # <Y v> = sqrt(8kT/pi m) int Y x e^-x dx
        I = quad(f, 0, 200, limit=200, points=[1, 10, 50])[0]
        tot += A * np.sqrt(8 * kB * T / (np.pi * m)) * I
    return msp * amu / (2 * rho) * tot * 3.156e7 * 1e4
print(f"{'T [K]':>8s} " + " ".join(f"{k:>22s}" for k in mats) + "   C/MgSiO3  C/Mg2SiO4")
for T in (3e5, 5e5, 1e6, 2e6, 5e6, 1e7, 3e7, 1e8):
    r = {k: dadt(T, v) for k, v in mats.items()}
    print(f"{T:8.0e} " + " ".join(f"{v:22.3e}" for v in r.values()) +
          f"   {r['graphite C']/r['MgSiO3 (enstatite)']:8.2f}  {r['graphite C']/r['Mg2SiO4 (forsterite)']:8.2f}")
