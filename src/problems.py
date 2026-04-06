"""
Module d'application des méthodes d'interpolation aux problèmes physiques.

Problème 1 : Refroidissement d'un composant électronique
Problème 2 : Écoulement dans un canal
"""

import numpy as np
from src.interpolation import PolynomialInterpolation


# ══════════════════════════════════════════════════════
#  PROBLÈME 1 — Refroidissement d'un composant
# ══════════════════════════════════════════════════════
class CoolingProblem:

    def __init__(self, t_data, T_data, T_ambient=20.0, h_coeff=50.0):

        # ── Données expérimentales ──────────────────────
        self.instants      = np.array(t_data, dtype=float)  # t en secondes
        self.temperatures  = np.array(T_data, dtype=float)  # T en °C

        # ── Constantes physiques ────────────────────────
        self.T_ambiante    = T_ambient   # température ambiante (°C)
        self.coeff_h       = h_coeff     # coefficient de transfert (J/°C)

        # ── Interpolateur polynomial ────────────────────
        self.interpolateur = PolynomialInterpolation(self.instants, self.temperatures)
        self.interpolateur.newton_coefficients()  # précalcul des coefficients

    def temperature(self, t_eval, method='newton'):
        return self.interpolateur.evaluate(t_eval, method=method)

    def print_questions(self):
        print("=" * 55)
        print("  PROBLÈME 1 — Refroidissement d'un composant")
        print("=" * 55)
        for t_q in [2.5, 7.3]:
            T_newton   = self.temperature(t_q, method='newton')
            T_lagrange = self.temperature(t_q, method='lagrange')
            print(f"\n  T(t = {t_q} s)")
            print(f"    Newton   : {T_newton:.4f} °C")
            print(f"    Lagrange : {T_lagrange:.4f} °C")


# ══════════════════════════════════════════════════════
#  PROBLÈME 2 — Écoulement dans un canal
# ══════════════════════════════════════════════════════
class FlowProblem:

    def __init__(self, x_data, v_data, width_func=None):

        # ── Données expérimentales ──────────────────────
        self.positions = np.array(x_data, dtype=float)  # x en mètres
        self.vitesses  = np.array(v_data, dtype=float)  # v en m/s

        # ── Géométrie du canal ──────────────────────────
        if width_func is None:
            self.largeur = lambda x: 0.5 + 0.1 * x  # w(x) en mètres
        else:
            self.largeur = width_func

        # ── Interpolateur polynomial ────────────────────
        self.interpolateur = PolynomialInterpolation(self.positions, self.vitesses)
        self.interpolateur.newton_coefficients()

    def velocity(self, x_eval, method='newton'):
        return self.interpolateur.evaluate(x_eval, method=method)

    def local_flow_rate(self, x_eval, method='newton'):
        vitesse  = self.velocity(x_eval, method=method)
        largeur  = self.largeur(np.asarray(x_eval, dtype=float))
        debit_local = vitesse * largeur          # q(x) = v(x) * w(x)
        return debit_local

    def print_questions(self):
        print("=" * 55)
        print("  PROBLÈME 2 — Écoulement dans un canal")
        print("=" * 55)
        for x_q in [1.0, 2.0, 3.5, 5.0]:
            v_n = self.velocity(x_q, method='newton')
            v_l = self.velocity(x_q, method='lagrange')
            print(f"    v(x={x_q}m)  Newton={v_n:.4f}  Lagrange={v_l:.4f}  m/s")