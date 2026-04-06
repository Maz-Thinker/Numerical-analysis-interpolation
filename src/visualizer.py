"""
Module de visualisation des résultats d'interpolation.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


class Visualizer:

    def __init__(self, style='seaborn-v0_8-darkgrid', figsize=(10, 6)):
        try:
            plt.style.use(style)
        except OSError:
            plt.style.use('ggplot')
        self.taille_figure = figsize

    # ──────────────────────────────────────────────────────
    #  1. Comparaison Newton vs Lagrange
    # ──────────────────────────────────────────────────────
    def plot_interpolation_comparison(self, x_data, y_data,
                                      interpolateurs, x_fin,
                                      titre="Comparaison des interpolations",
                                      xlabel="x", ylabel="y",
                                      chemin_sauvegarde=None):
        fig, ax = plt.subplots(figsize=self.taille_figure)

        couleurs = plt.cm.tab10.colors
        for idx, (nom, fonction) in enumerate(interpolateurs.items()):
            y_fin = fonction(x_fin)
            ax.plot(x_fin, y_fin, label=nom,
                    color=couleurs[idx % 10], linewidth=2)

        ax.scatter(x_data, y_data, color='black', zorder=5,
                   label='Données expérimentales', s=60)

        ax.set_title(titre, fontsize=14, fontweight='bold')
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.legend(fontsize=11)
        ax.grid(True)
        fig.tight_layout()

        if chemin_sauvegarde:
            fig.savefig(chemin_sauvegarde, dpi=150)
            print(f"  → Figure sauvegardée : {chemin_sauvegarde}")
        plt.close(fig)

    # ──────────────────────────────────────────────────────
    #  2. Phénomène de Runge
    # ──────────────────────────────────────────────────────
    def plot_runge_phenomenon(self, x_fin, y_exacte,
                              interpolations,
                              titre="Phénomène de Runge",
                              chemin_sauvegarde=None):
        fig, ax = plt.subplots(figsize=self.taille_figure)

        # Courbe exacte
        ax.plot(x_fin, y_exacte, 'k-', linewidth=2.5,
                label='f(x) exacte', zorder=5)

        # Courbes interpolées
        couleurs = ['steelblue', 'tomato', 'seagreen',
                    'darkorange', 'purple', 'saddlebrown']
        for idx, (label, y_interp) in enumerate(interpolations.items()):
            ax.plot(x_fin, y_interp, linestyle='--',
                    color=couleurs[idx % len(couleurs)],
                    linewidth=1.5, label=label)

        ax.set_ylim(-0.5, 1.5)
        ax.set_title(titre, fontsize=14, fontweight='bold')
        ax.set_xlabel("x", fontsize=12)
        ax.set_ylabel("f(x)", fontsize=12)
        ax.legend(fontsize=9, ncol=2)
        ax.grid(True)
        fig.tight_layout()

        if chemin_sauvegarde:
            fig.savefig(chemin_sauvegarde, dpi=150)
            print(f"  → Figure sauvegardée : {chemin_sauvegarde}")
        plt.close(fig)

    # ──────────────────────────────────────────────────────
    #  3. Analyse du refroidissement
    # ──────────────────────────────────────────────────────
    def plot_cooling_analysis(self, instants_data, temperatures_data,
                              instants_fin, T_newton, T_lagrange,
                              chemin_sauvegarde=None):
        fig, ax = plt.subplots(figsize=self.taille_figure)

        # Courbes interpolées
        ax.plot(instants_fin, T_newton,
                color='steelblue', linewidth=2, label='Newton')
        ax.plot(instants_fin, T_lagrange,
                color='tomato', linewidth=2,
                linestyle='--', label='Lagrange')

        # Points de mesure
        ax.scatter(instants_data, temperatures_data,
                   color='black', zorder=5, s=70,
                   label='Données expérimentales')

        # Marqueurs pour t=2.5 et t=7.3
        for t_q in [2.5, 7.3]:
            T_q = float(T_newton[np.argmin(np.abs(instants_fin - t_q))])
            ax.axvline(x=t_q, color='gray', linestyle=':', linewidth=1)
            ax.scatter([t_q], [T_q], color='green', zorder=6,
                       s=100, marker='*',
                       label=f'T(t={t_q}s) ≈ {T_q:.2f}°C')

        ax.set_title("Refroidissement d'un composant électronique",
                     fontsize=14, fontweight='bold')
        ax.set_xlabel("Temps t (s)", fontsize=12)
        ax.set_ylabel("Température T (°C)", fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True)
        fig.tight_layout()

        if chemin_sauvegarde:
            fig.savefig(chemin_sauvegarde, dpi=150)
            print(f"  → Figure sauvegardée : {chemin_sauvegarde}")
        plt.close(fig)

    # ──────────────────────────────────────────────────────
    #  4. Analyse de l'écoulement
    # ──────────────────────────────────────────────────────
    def plot_flow_analysis(self, positions_data, vitesses_data,
                           positions_fin, v_newton, v_lagrange,
                           fonction_largeur, chemin_sauvegarde=None):

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # ── Sous-graphe 1 : vitesse ──────────────────────
        ax1.plot(positions_fin, v_newton,
                 color='steelblue', linewidth=2, label='Newton')
        ax1.plot(positions_fin, v_lagrange,
                 color='tomato', linewidth=2,
                 linestyle='--', label='Lagrange')
        ax1.scatter(positions_data, vitesses_data,
                    color='black', zorder=5, s=60,
                    label='Données expérimentales')
        ax1.set_title("Profil de vitesse v(x)",
                      fontsize=13, fontweight='bold')
        ax1.set_xlabel("Position x (m)", fontsize=12)
        ax1.set_ylabel("Vitesse v (m/s)", fontsize=12)
        ax1.legend(fontsize=10)
        ax1.grid(True)

        # ── Sous-graphe 2 : débit local ──────────────────
        largeur_fin = fonction_largeur(positions_fin)
        debit_newton   = v_newton   * largeur_fin
        debit_lagrange = v_lagrange * largeur_fin

        ax2.plot(positions_fin, debit_newton,
                 color='steelblue', linewidth=2, label='q(x) Newton')
        ax2.plot(positions_fin, debit_lagrange,
                 color='tomato', linewidth=2,
                 linestyle='--', label='q(x) Lagrange')
        ax2.fill_between(positions_fin, debit_newton,
                         alpha=0.15, color='steelblue')
        ax2.set_title("Débit local q(x) = v(x)·w(x)",
                      fontsize=13, fontweight='bold')
        ax2.set_xlabel("Position x (m)", fontsize=12)
        ax2.set_ylabel("Débit local (m²/s)", fontsize=12)
        ax2.legend(fontsize=10)
        ax2.grid(True)

        fig.suptitle("Analyse de l'écoulement dans un canal",
                     fontsize=14, fontweight='bold')
        fig.tight_layout()

        if chemin_sauvegarde:
            fig.savefig(chemin_sauvegarde, dpi=150)
            print(f"  → Figure sauvegardée : {chemin_sauvegarde}")
        plt.close(fig)