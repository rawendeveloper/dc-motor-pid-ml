"""
simulation.py  —  Réponses temporelles + simulation PID boucle fermée
"""
import numpy as np
from scipy import signal
from systeme import get_coeffs
from discretisation import discretiser


def reponse_indicielle_continue(t_fin=5.0, n=1000, **kw):
    from systeme import R as dR, L as dL, Km as dKm, J as dJ, f as df
    num, den = get_coeffs(
        kw.get('R',dR), kw.get('L',dL), kw.get('Km',dKm),
        kw.get('J',dJ), kw.get('f',df)
    )
    t = np.linspace(0, t_fin, n)
    sys = signal.TransferFunction(num, den)
    t_out, y_out = signal.step(sys, T=t)
    return t_out, y_out


def reponse_impulsionnelle_continue(t_fin=5.0, n=1000, **kw):
    from systeme import R as dR, L as dL, Km as dKm, J as dJ, f as df
    num, den = get_coeffs(
        kw.get('R',dR), kw.get('L',dL), kw.get('Km',dKm),
        kw.get('J',dJ), kw.get('f',df)
    )
    t = np.linspace(0, t_fin, n)
    sys = signal.TransferFunction(num, den)
    t_out, y_out = signal.impulse(sys, T=t)
    return t_out, y_out


def reponse_indicielle_discrete(Te, t_fin=5.0, **kw):
    sys_d, _, _ = discretiser(Te, **kw)
    n = int(t_fin / Te)
    u = np.ones(n)
    t_k = np.arange(n) * Te
    _, y_k = signal.dlsim(sys_d, u)
    return t_k, y_k.flatten()


def reponse_impulsionnelle_discrete(Te, t_fin=5.0, **kw):
    sys_d, _, _ = discretiser(Te, **kw)
    n = int(t_fin / Te)
    u = np.zeros(n); u[0] = 1.0 / Te
    t_k = np.arange(n) * Te
    _, y_k = signal.dlsim(sys_d, u)
    return t_k, y_k.flatten()


def valeur_finale(**kw):
    from systeme import R as dR, L as dL, Km as dKm, J as dJ, f as df
    num, den = get_coeffs(
        kw.get('R',dR), kw.get('L',dL), kw.get('Km',dKm),
        kw.get('J',dJ), kw.get('f',df)
    )
    return num[0] / den[-1]


# ── PID boucle fermée ─────────────────────────────────────────────────────────
def simuler_pid(Kp, Ki, Kd, Te=0.05, t_fin=5.0, consigne=1.0, **kw):
    """Simulation discrète du moteur DC + contrôleur PID."""
    from systeme import R as dR, L as dL, Km as dKm, J as dJ, f as df
    num, den = get_coeffs(
        kw.get('R',dR), kw.get('L',dL), kw.get('Km',dKm),
        kw.get('J',dJ), kw.get('f',df)
    )
    n = int(t_fin / Te)
    t = np.arange(n) * Te

    # État discret du moteur (Euler)
    a0, a1, a2 = den
    y = 0.0; dy = 0.0
    integral = 0.0; e_prev = 0.0
    ys = []

    for _ in range(n):
        e = consigne - y
        integral += e * Te
        derivee = (e - e_prev) / Te
        u = Kp * e + Ki * integral + Kd * derivee
        u = np.clip(u, -50, 50)           # saturation commande
        ddy = (num[0] * u - a1 * dy - a2 * y) / a0
        dy += ddy * Te
        y  += dy  * Te
        ys.append(y)
        e_prev = e

    return t, np.array(ys)


def score_pid(Kp, Ki, Kd, Te=0.05, t_fin=5.0, consigne=1.0, **kw):
    """Critère J = 0.4·dépassement + 0.4·ts + 0.2·erreur_statique."""
    t, y = simuler_pid(Kp, Ki, Kd, Te, t_fin, consigne, **kw)
    vf = valeur_finale(**kw)
    if vf == 0: vf = 1e-9

    overshoot  = max(0, (np.max(y) - consigne) / consigne)
    # temps établissement (±5 % de la consigne)
    bande = 0.05 * consigne
    ts = t_fin
    for i in range(len(y)-1, -1, -1):
        if abs(y[i] - consigne) > bande:
            ts = t[i]
            break
    ss_error = abs(y[-1] - consigne) / consigne
    return 0.4 * overshoot + 0.4 * (ts / t_fin) + 0.2 * ss_error
