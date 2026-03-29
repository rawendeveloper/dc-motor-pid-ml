"""
systeme.py  —  Paramètres physiques du moteur DC + transmittance H(s)

Modèle du moteur DC (vitesse angulaire / tension) :
    H(s) = Km / [(Ls+R)(Js+f) + Km²]
         = Km / [LJ·s² + (Lf+RJ)·s + (Rf+Km²)]
"""

# ── Paramètres physiques (modifiables) ────────────────────────────────────────
R  = 1.0    # Résistance de l'induit      (Ω)
L  = 0.5    # Inductance de l'induit      (H)
Km = 0.01   # Constante électromécanique  (V·s/rad)
J  = 0.01   # Moment d'inertie du rotor   (kg·m²)
f  = 0.1    # Frottement visqueux         (N·m·s/rad)

# ── Coefficients de H(s) = Km / (a·s² + b·s + c) ────────────────────────────
def get_coeffs(R=R, L=L, Km=Km, J=J, f=f):
    a = L * J
    b = L * f + R * J
    c = R * f + Km ** 2
    return [Km], [a, b, c]

NUM_S, DEN_S = get_coeffs()

def afficher_parametres(R=R, L=L, Km=Km, J=J, f=f):
    num, den = get_coeffs(R, L, Km, J, f)
    print("=" * 55)
    print("   PARAMÈTRES DU MOTEUR DC")
    print("=" * 55)
    print(f"  R  = {R} Ω      L  = {L} H")
    print(f"  Km = {Km}       J  = {J} kg·m²     f = {f}")
    print(f"  H(s) = {num[0]} / ({den[0]}s² + {den[1]:.4f}s + {den[2]:.5f})")
    print("=" * 55)
