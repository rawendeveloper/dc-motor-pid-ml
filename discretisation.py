"""
discretisation.py  —  H(s) → H(z) par ZOH, pôles/zéros
"""
import numpy as np
from scipy import signal
from systeme import get_coeffs


def discretiser(Te, R=None, L=None, Km=None, J=None, f=None):
    from systeme import R as dR, L as dL, Km as dKm, J as dJ, f as df
    num, den = get_coeffs(
        R  or dR, L  or dL, Km or dKm,
        J  or dJ, f  or df
    )
    sys_c = signal.TransferFunction(num, den)
    sys_d = sys_c.to_discrete(Te, method='zoh')
    return sys_d, sys_d.num, sys_d.den


def poles_zeros_continu(R=None, L=None, Km=None, J=None, f=None):
    from systeme import R as dR, L as dL, Km as dKm, J as dJ, f as df
    num, den = get_coeffs(R or dR, L or dL, Km or dKm, J or dJ, f or df)
    zeros, poles, _ = signal.tf2zpk(num, den)
    return zeros, poles


def poles_zeros_discret(Te, **kw):
    _, num_z, den_z = discretiser(Te, **kw)
    zeros, poles, _ = signal.tf2zpk(num_z, den_z)
    return zeros, poles


def afficher_transmittances(Te, **kw):
    from systeme import R as dR, L as dL, Km as dKm, J as dJ, f as df
    num, den = get_coeffs(
        kw.get('R', dR), kw.get('L', dL), kw.get('Km', dKm),
        kw.get('J', dJ), kw.get('f', df)
    )
    _, num_z, den_z = discretiser(Te, **kw)
    z_d, p_d = poles_zeros_discret(Te, **kw)
    z_c, p_c = poles_zeros_continu(**kw)

    print(f"\n  H(s) num={np.round(num,6)}  den={np.round(den,6)}")
    print(f"  H(z) Te={Te}s  num={np.round(num_z,6)}  den={np.round(den_z,6)}")
    print(f"  Pôles H(s) : {np.round(p_c,4)}")
    print(f"  Pôles H(z) : {np.round(p_d,4)}")
    stable = all(np.abs(p_d) < 1)
    print(f"  Stabilité  : {'✓ Stable' if stable else '✗ Instable'}")
