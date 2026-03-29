"""
main.py  —  Point d'entrée du projet

Usage :
    python main.py          # Dashboard seul (sans ML)
    python main.py --ml     # Dashboard + optimisation PID par ML

Le dashboard est UNE SEULE fenêtre interactive avec :
  - Sliders pour modifier R, L, Km, J, f, Te en temps réel
  - 4 graphes qui se mettent à jour instantanément
  - Animation du rotor
  - Comparaison PID Manuel vs ML (avec --ml)
  - Panneau métriques (pôles, valeur finale, stabilité)
"""

import sys
from systeme import afficher_parametres
from discretisation import afficher_transmittances

# ── Arguments ────────────────────────────────────────────────────────────────
run_ml = '--ml' in sys.argv

# ── Console ───────────────────────────────────────────────────────────────────
afficher_parametres()
afficher_transmittances(Te=0.05)

# ── ML (optionnel) ────────────────────────────────────────────────────────────
res_ml = None
if run_ml:
    try:
        from pid_ml import pipeline_ml
        res_ml = pipeline_ml(Te=0.05, t_fin=5.0, n_data=600)
        print(f"\n  Gains optimaux : Kp={res_ml['Kp_opt']:.3f}  "
              f"Ki={res_ml['Ki_opt']:.3f}  Kd={res_ml['Kd_opt']:.3f}")
        print(f"  Amélioration   : {res_ml['amelioration']:.1f}%\n")
    except ImportError:
        print("  [!] scikit-learn non installé — pip install scikit-learn")
        print("      Lancement du dashboard sans ML.\n")

# ── Dashboard ─────────────────────────────────────────────────────────────────
print("\n✓ Lancement du dashboard interactif...")
print("  → Modifiez les sliders pour voir tous les graphes se mettre à jour\n")

from visualisation import lancer_dashboard
fig, ani = lancer_dashboard(res_ml=res_ml)
