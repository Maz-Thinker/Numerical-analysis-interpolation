"""
Programme principal — Partie Interpolation
Projet d'Analyse Numérique IGL3
"""

import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from src.interpolation import PolynomialInterpolation
from src.problems import CoolingProblem, FlowProblem
from src.visualizer import Visualizer

# ── Dossier de sortie des figures ──────────────────────
OUTPUT_DIR = "results/figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════
#  DONNÉES EXPÉRIMENTALES
# ══════════════════════════════════════════════════════

# Problème 1 — Refroidissement
t_data = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
T_data = np.array([90, 85, 72, 63, 58, 52, 48, 45, 43, 41, 40], dtype=float)

# Problème 2 — Écoulement
x_data = np.array([0, 0.5, 1.2, 1.8, 2.5, 3.1, 3.7, 4.2, 4.8, 5.3, 6.0])
v_data = np.array([0, 2.1, 3.8, 5.2, 6.4, 7.0, 7.3, 7.2, 6.8, 5.9, 4.5])

viz = Visualizer()

# ══════════════════════════════════════════════════════
#  PARTIE 1 — PHÉNOMÈNE DE RUNGE
# ══════════════════════════════════════════════════════

def runge(x):
    return 1.0 / (1.0 + 25.0 * x**2)

def chebyshev_nodes(n, a=-1, b=1):
    k = np.arange(1, n + 1)
    x_unit = np.cos((2*k - 1) / (2*n) * np.pi)
    return (a + b) / 2 + (b - a) / 2 * x_unit

print("\n" + "═"*55)
print("  ÉTUDE DU PHÉNOMÈNE DE RUNGE")
print("═"*55)

x_fin_runge = np.linspace(-1, 1, 500)
y_exacte    = runge(x_fin_runge)

interpolations_runge = {}
for n in [5, 10, 15]:
    # Points équidistants
    x_eq = np.linspace(-1, 1, n)
    pi_eq = PolynomialInterpolation(x_eq, runge(x_eq))
    interpolations_runge[f"Équidistant n={n}"] = pi_eq.evaluate(x_fin_runge)

    # Points de Tchebychev
    x_ch = chebyshev_nodes(n)
    pi_ch = PolynomialInterpolation(x_ch, runge(x_ch))
    interpolations_runge[f"Tchebychev  n={n}"] = pi_ch.evaluate(x_fin_runge)

viz.plot_runge_phenomenon(
    x_fin_runge, y_exacte, interpolations_runge,
    titre="Phénomène de Runge — Équidistant vs Tchebychev",
    chemin_sauvegarde=f"{OUTPUT_DIR}/runge.png"
)

# ══════════════════════════════════════════════════════
#  PARTIE 2 — REFROIDISSEMENT
# ══════════════════════════════════════════════════════

print("\n" + "═"*55)
print("  PROBLÈME 1 — REFROIDISSEMENT")
print("═"*55)

cooling = CoolingProblem(t_data, T_data)
cooling.print_questions()

t_fin      = np.linspace(0, 10, 300)
T_newton   = cooling.temperature(t_fin, method='newton')
T_lagrange = cooling.temperature(t_fin, method='lagrange')

viz.plot_cooling_analysis(
    t_data, T_data, t_fin, T_newton, T_lagrange,
    chemin_sauvegarde=f"{OUTPUT_DIR}/refroidissement.png"
)

# ══════════════════════════════════════════════════════
#  PARTIE 3 — ÉCOULEMENT
# ══════════════════════════════════════════════════════

print("\n" + "═"*55)
print("  PROBLÈME 2 — ÉCOULEMENT")
print("═"*55)

flow = FlowProblem(x_data, v_data)
flow.print_questions()

x_fin      = np.linspace(0, 6, 300)
v_newton   = flow.velocity(x_fin, method='newton')
v_lagrange = flow.velocity(x_fin, method='lagrange')

viz.plot_flow_analysis(
    x_data, v_data, x_fin,
    v_newton, v_lagrange,
    flow.largeur,
    chemin_sauvegarde=f"{OUTPUT_DIR}/ecoulement.png"
)

# ══════════════════════════════════════════════════════
#  RÉSUMÉ
# ══════════════════════════════════════════════════════

print("\n" + "═"*55)
print("  RÉSUMÉ DES RÉSULTATS")
print("═"*55)
print("\n  [ Refroidissement ]")
for t_q in [2.5, 7.3]:
    Tn = float(cooling.temperature(t_q, 'newton'))
    Tl = float(cooling.temperature(t_q, 'lagrange'))
    print(f"    T(t={t_q}s) → Newton={Tn:.4f}°C | Lagrange={Tl:.4f}°C")

print(f"\n  ✔ Figures sauvegardées dans '{OUTPUT_DIR}'\n")