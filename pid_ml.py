"""
pid_ml.py  —  Optimisation des gains PID par Random Forest (scikit-learn)
"""
import numpy as np
from simulation import score_pid, simuler_pid


def generer_dataset(n=600, Te=0.05, t_fin=5.0, **kw):
    """
    Génère n triplets (Kp, Ki, Kd) aléatoires et calcule leur score J.
    Retourne X (features) et y (scores).
    """
    print(f"  Génération du dataset ({n} simulations)...")
    Kp_vals = np.random.uniform(0.1, 30,  n)
    Ki_vals = np.random.uniform(0.0,  8,  n)
    Kd_vals = np.random.uniform(0.0,  3,  n)

    scores = []
    for i in range(n):
        s = score_pid(Kp_vals[i], Ki_vals[i], Kd_vals[i], Te, t_fin, **kw)
        scores.append(s)
        if (i+1) % 100 == 0:
            print(f"    {i+1}/{n} — meilleur score so far: {min(scores):.4f}")

    X = np.column_stack([Kp_vals, Ki_vals, Kd_vals])
    y = np.array(scores)
    return X, y


def entrainer_modele(X, y):
    """Entraîne un RandomForestRegressor sur (X, y)."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)

    model = RandomForestRegressor(n_estimators=200, max_depth=12,
                                  random_state=42, n_jobs=-1)
    model.fit(X_sc, y)
    print(f"  Modèle entraîné — R² train: {model.score(X_sc, y):.4f}")
    return model, scaler


def optimiser_pid(model, scaler, n_candidats=5000, **kw):
    """Trouve les gains optimaux en évaluant n_candidats via le modèle ML."""
    Kp_c = np.random.uniform(0.1, 30,  n_candidats)
    Ki_c = np.random.uniform(0.0,  8,  n_candidats)
    Kd_c = np.random.uniform(0.0,  3,  n_candidats)
    X_c  = np.column_stack([Kp_c, Ki_c, Kd_c])
    X_sc = scaler.transform(X_c)

    pred   = model.predict(X_sc)
    best_i = np.argmin(pred)
    Kp_opt, Ki_opt, Kd_opt = X_c[best_i]

    # Score réel (simulation)
    score_reel = score_pid(Kp_opt, Ki_opt, Kd_opt, **kw)
    return Kp_opt, Ki_opt, Kd_opt, score_reel


def pipeline_ml(Te=0.05, t_fin=5.0, n_data=600, **kw):
    """
    Pipeline complet :
      1. Génère dataset
      2. Entraîne Random Forest
      3. Optimise les gains
      4. Retourne les gains et les courbes de réponse
    """
    print("\n=== OPTIMISATION PID PAR MACHINE LEARNING ===")

    # Gains de référence (Ziegler-Nichols approx)
    Kp_ref, Ki_ref, Kd_ref = 5.0, 0.5, 0.1
    score_ref = score_pid(Kp_ref, Ki_ref, Kd_ref, Te, t_fin, **kw)
    print(f"  PID manuel  — Kp={Kp_ref} Ki={Ki_ref} Kd={Kd_ref}  J={score_ref:.4f}")

    X, y = generer_dataset(n_data, Te, t_fin, **kw)
    model, scaler = entrainer_modele(X, y)
    Kp_opt, Ki_opt, Kd_opt, score_opt = optimiser_pid(model, scaler, **kw)

    print(f"  PID ML opt  — Kp={Kp_opt:.3f} Ki={Ki_opt:.3f} Kd={Kd_opt:.3f}  J={score_opt:.4f}")
    amelioration = (score_ref - score_opt) / score_ref * 100
    print(f"  Amélioration: {amelioration:.1f}%")

    t_ref, y_ref = simuler_pid(Kp_ref, Ki_ref, Kd_ref, Te, t_fin, **kw)
    t_opt, y_opt = simuler_pid(Kp_opt, Ki_opt, Kd_opt, Te, t_fin, **kw)

    return {
        'Kp_ref': Kp_ref, 'Ki_ref': Ki_ref, 'Kd_ref': Kd_ref, 'score_ref': score_ref,
        'Kp_opt': Kp_opt, 'Ki_opt': Ki_opt, 'Kd_opt': Kd_opt, 'score_opt': score_opt,
        'amelioration': amelioration,
        't_ref': t_ref, 'y_ref': y_ref,
        't_opt': t_opt, 'y_opt': y_opt,
        'model': model, 'scaler': scaler,
        'X_data': X, 'y_data': y
    }
