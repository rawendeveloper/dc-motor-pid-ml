"""
visualisation.py  —  Dashboard unifié : TOUS les graphes dans UNE SEULE fenêtre
                      + sliders interactifs pour modifier les paramètres en live
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.animation as animation
from matplotlib.widgets import Slider, Button
from matplotlib.patches import Circle, FancyArrowPatch
import matplotlib.patches as mpatches

from systeme import get_coeffs
from discretisation import poles_zeros_continu, poles_zeros_discret, discretiser
from simulation import (reponse_indicielle_continue, reponse_impulsionnelle_continue,
                        reponse_indicielle_discrete, reponse_impulsionnelle_discrete,
                        valeur_finale, simuler_pid)

# ── Palette ───────────────────────────────────────────────────────────────────
C_CONT   = '#2196F3'
C_DISC   = '#F44336'
C_TEAL   = '#009688'
C_AMBER  = '#FF9800'
C_PURPLE = '#7C4DFF'
C_GREEN  = '#4CAF50'
C_GRAY   = '#9E9E9E'
C_BG     = '#FAFAFA'
C_GRID   = '#EEEEEE'

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.facecolor': C_BG,
    'figure.facecolor': '#F5F5F5',
    'axes.grid': True,
    'grid.color': C_GRID,
    'grid.linewidth': 0.6,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.labelsize': 8,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
})

# ════════════════════════════════════════════════════════════════════════════════
# DASHBOARD PRINCIPAL
# ════════════════════════════════════════════════════════════════════════════════
def lancer_dashboard(res_ml=None):
    """
    Fenêtre unique avec :
      - Ligne de sliders (R, L, Km, J, f, Te)
      - 6 graphes réarrangés en grille 3×2 + animation rotor
      - Panneau métriques en temps réel
      - Comparaison PID manuel vs ML (si res_ml fourni)
    """
    fig = plt.figure(figsize=(18, 11))
    fig.suptitle('Simulation Moteur DC — Dashboard Interactif', fontsize=14,
                 fontweight='bold', color='#212121', y=0.98)

    # ── Layout général ────────────────────────────────────────────────────────
    # Sliders en haut, puis grille de plots, panneau métriques à droite
    outer = gridspec.GridSpec(2, 1, figure=fig,
                              height_ratios=[1, 10],
                              hspace=0.08,
                              left=0.04, right=0.96, top=0.95, bottom=0.04)

    slider_area = outer[0]
    main_area   = outer[1]

    # Grille principale : plots (gauche) + métriques (droite)
    inner = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=main_area,
        width_ratios=[5, 1], wspace=0.06
    )

    plot_grid = gridspec.GridSpecFromSubplotSpec(
        3, 3, subplot_spec=inner[0],
        hspace=0.42, wspace=0.32
    )

    ax1  = fig.add_subplot(plot_grid[0, 0])   # Réponse indicielle
    ax2  = fig.add_subplot(plot_grid[0, 1])   # Réponse impulsionnelle
    ax3  = fig.add_subplot(plot_grid[0, 2])   # Pôles/Zéros plan Z
    ax4  = fig.add_subplot(plot_grid[1, 0])   # Effet Te
    ax5  = fig.add_subplot(plot_grid[1, 1])   # PID Manuel vs ML
    ax6  = fig.add_subplot(plot_grid[1, 2])   # Score J dataset ML
    ax_rotor = fig.add_subplot(plot_grid[2, :])  # Animation rotor (pleine largeur)

    # Panneau métriques
    ax_info = fig.add_subplot(inner[1])
    ax_info.axis('off')

    # ── Sliders ───────────────────────────────────────────────────────────────
    slider_specs = [
        ('R',  'R (Ω)',   0.1,  5.0,  1.0,  0.1),
        ('L',  'L (H)',   0.05, 2.0,  0.5,  0.05),
        ('Km', 'Km',      0.001,0.5,  0.01, 0.001),
        ('J',  'J (kg·m²)',0.001,0.2, 0.01, 0.001),
        ('f',  'f (fric)',0.01, 1.0,  0.1,  0.01),
        ('Te', 'Te (s)',  0.01, 0.5,  0.05, 0.01),
    ]
    sliders = {}
    slider_axes = []
    n = len(slider_specs)
    for i, (key, label, vmin, vmax, vinit, vstep) in enumerate(slider_specs):
        left = 0.04 + i * (0.92 / n)
        ax_sl = fig.add_axes([left, 0.915, 0.92/n - 0.01, 0.025])
        sl = Slider(ax_sl, label, vmin, vmax, valinit=vinit,
                    valstep=vstep, color='#2196F3')
        sl.label.set_fontsize(8)
        sl.valtext.set_fontsize(8)
        sliders[key] = sl
        slider_axes.append(ax_sl)

    # ── Titres des axes ───────────────────────────────────────────────────────
    ax1.set_title('Réponse indicielle', fontsize=8, fontweight='bold', pad=4)
    ax2.set_title('Réponse impulsionnelle', fontsize=8, fontweight='bold', pad=4)
    ax3.set_title('Pôles/Zéros — Plan Z', fontsize=8, fontweight='bold', pad=4)
    ax4.set_title('Effet de Te', fontsize=8, fontweight='bold', pad=4)
    ax5.set_title('PID Manuel vs ML', fontsize=8, fontweight='bold', pad=4)
    ax6.set_title('Dataset ML — Score J', fontsize=8, fontweight='bold', pad=4)
    ax_rotor.set_title('Animation du rotor', fontsize=8, fontweight='bold', pad=4)

    for ax in [ax1,ax2,ax3,ax4,ax5,ax6]:
        ax.set_xlabel('Temps (s)', fontsize=7)

    ax1.set_ylabel('ω (rad/s/V)', fontsize=7)
    ax2.set_ylabel('ω (rad/s)',   fontsize=7)
    ax3.set_ylabel('Im(z)',       fontsize=7)
    ax3.set_xlabel('Re(z)',       fontsize=7)
    ax4.set_ylabel('ω (rad/s/V)', fontsize=7)
    ax5.set_ylabel('ω (rad/s/V)', fontsize=7)
    ax6.set_xlabel('Score J', fontsize=7)
    ax6.set_ylabel('Count',   fontsize=7)

    # ── Objets de tracé (mis à jour dynamiquement) ────────────────────────────
    line_cont,   = ax1.plot([], [], color=C_CONT,   lw=1.8, label='H(s) continu')
    line_disc,   = ax1.plot([], [], color=C_DISC,   lw=1.4, ls='--', label='H(z) discret')
    line_fv,     = ax1.plot([], [], color=C_GRAY,   lw=1,   ls=':',  label='Valeur finale')
    ax1.legend(fontsize=6, loc='lower right')

    line_imp_c,  = ax2.plot([], [], color=C_TEAL,  lw=1.8, label='continu')
    stem_dots,   = ax2.plot([], [], 'o', color=C_AMBER, ms=3, label='discret', zorder=5)
    stem_segs    = []   # liste de Line2D pour les segments verticaux
    ax2.legend(fontsize=6)

    # Plan Z
    theta = np.linspace(0, 2*np.pi, 300)
    ax3.plot(np.cos(theta), np.sin(theta), color=C_GRAY, lw=0.8, ls='--', alpha=0.6)
    ax3.axhline(0, color=C_GRAY, lw=0.5, alpha=0.5)
    ax3.axvline(0, color=C_GRAY, lw=0.5, alpha=0.5)
    scatter_pz, = ax3.plot([], [], 'x', ms=10, mew=2.5, color=C_CONT)
    ax3.set_aspect('equal'); ax3.set_xlim(-1.5, 1.5); ax3.set_ylim(-1.5, 1.5)
    stab_text = ax3.text(0, -1.3, '', ha='center', fontsize=8, fontweight='bold')

    # Effet Te
    te_colors = [C_TEAL, C_CONT, C_AMBER, C_DISC]
    te_vals   = [0.02, 0.05, 0.15, 0.35]
    te_lines  = []
    for col, te in zip(te_colors, te_vals):
        l, = ax4.plot([], [], color=col, lw=1.3, label=f'Te={te}s')
        te_lines.append(l)
    line_cont4, = ax4.plot([], [], color=C_GRAY, lw=1, ls='--', alpha=0.5, label='continu')
    ax4.legend(fontsize=6, ncol=2)

    # PID
    if res_ml:
        line_pid_ref, = ax5.plot(res_ml['t_ref'], res_ml['y_ref'],
                                 color=C_AMBER, lw=1.5, label=f"Manuel J={res_ml['score_ref']:.3f}")
        line_pid_opt, = ax5.plot(res_ml['t_opt'], res_ml['y_opt'],
                                 color=C_GREEN, lw=1.8, label=f"ML opt J={res_ml['score_opt']:.3f}")
        ax5.axhline(1.0, color=C_GRAY, lw=0.8, ls=':')
        ax5.legend(fontsize=6)
        ax5.set_ylim(-0.1, max(np.max(res_ml['y_ref']), np.max(res_ml['y_opt']))*1.2 + 0.1)
        # Score distribution
        ax6.hist(res_ml['y_data'], bins=30, color=C_PURPLE, alpha=0.7, edgecolor='white', lw=0.3)
        ax6.axvline(res_ml['score_ref'], color=C_AMBER, lw=1.5, ls='--', label='Manuel')
        ax6.axvline(res_ml['score_opt'], color=C_GREEN,  lw=1.5, ls='--', label='ML')
        ax6.legend(fontsize=6)
    else:
        ax5.text(0.5, 0.5, 'ML non exécuté\n(lancer avec --ml)',
                 ha='center', va='center', transform=ax5.transAxes, fontsize=8, color=C_GRAY)
        ax6.text(0.5, 0.5, 'ML non exécuté', ha='center', va='center',
                 transform=ax6.transAxes, fontsize=8, color=C_GRAY)

    # ── Animation rotor ───────────────────────────────────────────────────────
    ax_rotor.set_xlim(-1, 11); ax_rotor.set_ylim(-1.3, 1.3)
    ax_rotor.set_aspect('equal'); ax_rotor.axis('off')

    stator  = Circle((1.5, 0), 1.1, color='#B0BEC5', fill=True, zorder=1)
    rotor   = Circle((1.5, 0), 0.8, color='#ECEFF1', fill=True, ec='#546E7A', lw=1.5, zorder=2)
    ax_rotor.add_patch(stator); ax_rotor.add_patch(rotor)
    arrow = ax_rotor.annotate('', xy=(1.5+0.65, 0), xytext=(1.5, 0),
                              arrowprops=dict(arrowstyle='->', color=C_DISC, lw=2.0), zorder=3)
    t_txt = ax_rotor.text(1.5, -1.2, 't=0.00s', ha='center', fontsize=7, color='#546E7A')
    w_txt = ax_rotor.text(1.5,  1.15, 'ω=0.0000', ha='center', fontsize=7,
                          fontweight='bold', color=C_DISC)

    # Mini courbe vitesse dans ax_rotor
    ax_mini = fig.add_axes([0.35, 0.035, 0.58, 0.085])
    ax_mini.set_facecolor(C_BG)
    ax_mini.set_xlabel('Temps (s)', fontsize=7)
    ax_mini.set_ylabel('ω', fontsize=7)
    ax_mini.tick_params(labelsize=6)
    ax_mini.grid(True, color=C_GRID, lw=0.5)
    line_mini_bg, = ax_mini.plot([], [], color=C_CONT, lw=1, alpha=0.3)
    line_mini,    = ax_mini.plot([], [], color=C_CONT, lw=1.6)
    dot_mini,     = ax_mini.plot([], [], 'o', color=C_DISC, ms=5, zorder=5)

    # ── Panneau info ──────────────────────────────────────────────────────────
    info_text = ax_info.text(0.05, 0.95, '', transform=ax_info.transAxes,
                             fontsize=7.5, va='top', ha='left',
                             fontfamily='monospace',
                             bbox=dict(boxstyle='round,pad=0.5', fc='white',
                                       ec='#BDBDBD', lw=0.8))

    # ── Données d'animation ───────────────────────────────────────────────────
    anim_state = {'t': np.array([]), 'y': np.array([]), 'angle': 0.0, 'frame': 0}

    # ── Fonction de mise à jour ───────────────────────────────────────────────
    def update_all(val=None):
        p = {k: sliders[k].val for k in sliders}
        R, L, Km, J, f, Te = p['R'], p['L'], p['Km'], p['J'], p['f'], p['Te']

        # ── 1. Réponse indicielle ─────────────────────────────────────────────
        t_c, y_c = reponse_indicielle_continue(**p)
        t_d, y_d = reponse_indicielle_discrete(Te, **{k:v for k,v in p.items() if k!='Te'})
        fv = valeur_finale(**{k:v for k,v in p.items() if k!='Te'})
        line_cont.set_data(t_c, y_c)
        line_disc.set_data(t_d, y_d)
        line_fv.set_data([0, 5], [fv, fv])
        ymax1 = max(fv*1.35, np.max(y_c)*1.1, np.max(np.abs(y_d))*1.1) if len(y_d) else fv*1.35
        ymin1 = min(0, np.min(y_d)*1.1) if len(y_d) else 0
        ax1.set_xlim(0, 5); ax1.set_ylim(ymin1, ymax1)

        # ── 2. Réponse impulsionnelle ─────────────────────────────────────────
        t_ic, y_ic = reponse_impulsionnelle_continue(**{k:v for k,v in p.items() if k!='Te'})
        line_imp_c.set_data(t_ic, y_ic)
        t_id, y_id = reponse_impulsionnelle_discrete(Te, **{k:v for k,v in p.items() if k!='Te'})
        # Mise à jour segments verticaux (stem manuel)
        for seg in stem_segs: seg.remove()
        stem_segs.clear()
        for ti, yi in zip(t_id, y_id):
            seg, = ax2.plot([ti, ti], [0, yi], color=C_AMBER, lw=0.8, alpha=0.6)
            stem_segs.append(seg)
        stem_dots.set_data(t_id, y_id)
        ymax2 = float(np.max(np.abs(y_ic))) * 1.3 if len(y_ic) > 0 else 1.0
        ax2.set_xlim(0, 5); ax2.set_ylim(-ymax2 * 0.2, ymax2)

        # ── 3. Pôles/Zéros ────────────────────────────────────────────────────
        z_d, p_d = poles_zeros_discret(Te, **{k:v for k,v in p.items() if k!='Te'})
        scatter_pz.set_data(np.real(p_d), np.imag(p_d))
        stable = all(np.abs(p_d) < 1)
        scatter_pz.set_color(C_CONT if stable else C_DISC)
        stab_text.set_text('✓ Stable' if stable else '✗ Instable !')
        stab_text.set_color(C_GREEN if stable else C_DISC)

        # ── 4. Effet Te ───────────────────────────────────────────────────────
        t_c4, y_c4 = reponse_indicielle_continue(**{k:v for k,v in p.items() if k!='Te'})
        line_cont4.set_data(t_c4, y_c4)
        all_y4 = list(y_c4)
        for l4, te4 in zip(te_lines, te_vals):
            try:
                t4, y4 = reponse_indicielle_discrete(te4, **{k:v for k,v in p.items() if k!='Te'})
                l4.set_data(t4, y4)
                all_y4.extend(y4)
            except Exception:
                l4.set_data([], [])
        ymax4 = max(fv*1.35, np.max(np.abs(all_y4))*1.1) if all_y4 else fv*1.35
        ymin4 = min(0, np.min(all_y4)*1.1) if all_y4 else 0
        ax4.set_xlim(0, 5); ax4.set_ylim(ymin4, ymax4)

        # ── Métriques panneau ─────────────────────────────────────────────────
        z_c, p_c = poles_zeros_continu(**{k:v for k,v in p.items() if k!='Te'})
        info = (
            f"═══ SYSTÈME ═══\n"
            f"H(s) = {Km:.4f} /\n"
            f"  ({L*J:.4f}s²\n"
            f"  +{L*f+R*J:.4f}s\n"
            f"  +{R*f+Km**2:.5f})\n\n"
            f"Valeur finale:\n  {fv:.5f} rad/s/V\n\n"
            f"═ PÔLES H(s) ═\n"
            f"  s₁={np.real(p_c[0]):.3f}\n"
            f"  s₂={np.real(p_c[-1]):.3f}\n\n"
            f"═ PÔLES H(z) ═\n"
            f"  z₁={np.real(p_d[0]):.4f}\n"
            f"  z₂={np.real(p_d[-1]):.4f}\n\n"
            f"Stabilité:\n  {'✓ OK' if stable else '✗ NON'}\n\n"
            f"═══ Te={Te}s ═══\n"
            f"Shannon:\n  fN={1/(2*Te):.1f} Hz"
        )
        info_text.set_text(info)

        # ── Données animation ─────────────────────────────────────────────────
        anim_state['t'] = t_d
        anim_state['y'] = y_d
        anim_state['frame'] = 0

        # Mini courbe
        line_mini_bg.set_data(t_d, y_d)
        if len(y_d):
            ax_mini.set_xlim(0, t_d[-1])
            ax_mini.set_ylim(min(0, np.min(y_d)*1.1), np.max(np.abs(y_d))*1.3)

        fig.canvas.draw_idle()

    for sl in sliders.values():
        sl.on_changed(update_all)

    # ── Animation ─────────────────────────────────────────────────────────────
    def animate(frame):
        t_arr = anim_state['t']
        y_arr = anim_state['y']
        if len(t_arr) == 0:
            return arrow, t_txt, w_txt, line_mini, dot_mini

        i = frame % len(t_arr)
        # Intégration de la position angulaire
        angle = np.sum(y_arr[:i+1]) * sliders['Te'].val

        dx = 0.65 * np.cos(angle)
        dy = 0.65 * np.sin(angle)
        arrow.xy    = (1.5 + dx, dy)
        arrow.xyann = (1.5, 0)

        t_txt.set_text(f't={t_arr[i]:.2f}s')
        w_txt.set_text(f'ω={y_arr[i]:.4f} rad/s/V')

        line_mini.set_data(t_arr[:i+1], y_arr[:i+1])
        dot_mini.set_data([t_arr[i]], [y_arr[i]])

        return arrow, t_txt, w_txt, line_mini, dot_mini

    ani = animation.FuncAnimation(fig, animate, interval=60, blit=False)

    # ── Bouton Reset ──────────────────────────────────────────────────────────
    ax_reset = fig.add_axes([0.002, 0.93, 0.035, 0.025])
    btn_reset = Button(ax_reset, 'Reset', color='#EEEEEE', hovercolor='#BDBDBD')
    btn_reset.label.set_fontsize(7)

    def reset(event):
        defaults = {'R':1.0,'L':0.5,'Km':0.01,'J':0.01,'f':0.1,'Te':0.05}
        for k, sl in sliders.items():
            sl.set_val(defaults[k])
    btn_reset.on_clicked(reset)

    # Lancement initial
    update_all()

    fig.text(0.5, 0.002,
             '← Modifiez les sliders en haut pour voir tous les graphes se mettre à jour en temps réel →',
             ha='center', fontsize=7.5, color='#757575', style='italic')

    plt.show()
    return fig, ani
