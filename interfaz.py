"""Interfaz para mostrar el GWO con jerarquias estocasticas en funcionamiento.

Uso:  python interfaz.py
Permite elegir el problema, Pf, el tamano de la manada, las iteraciones y la
semilla. Anima la convergencia, el porcentaje de lobos factibles y la manada
proyectada en las dos primeras variables.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, RadioButtons, Slider

from gwo_sr import PROBLEMAS, evaluar, gwo_sr

NOMBRES = {"resorte": ("d (alambre)", "D (espira)", "n (espiras)"),
           "viga": ("h", "l", "t", "b")}


class Interfaz:
    """Ventana con los controles y las tres graficas."""

    def __init__(self):
        """Crea la figura, los ejes de las graficas y los controles."""
        self.fig = plt.figure(figsize=(13, 7))
        self.fig.canvas.manager.set_window_title("GWO + jerarquías estocásticas")
        self.ax_conv = self.fig.add_axes([0.28, 0.56, 0.69, 0.37])
        self.ax_fact = self.fig.add_axes([0.28, 0.09, 0.30, 0.34])
        self.ax_mana = self.fig.add_axes([0.66, 0.09, 0.31, 0.34])

        self.fig.text(0.02, 0.95, "Problema", weight="bold")
        self.r_prob = RadioButtons(self.fig.add_axes([0.02, 0.82, 0.18, 0.12]),
                                   ["resorte", "viga"])
        self.fig.text(0.02, 0.78, "Pf", weight="bold")
        self.r_pf = RadioButtons(self.fig.add_axes([0.02, 0.62, 0.18, 0.15]),
                                 ["0.2", "0.45", "0.8"], active=1)
        self.s_n = Slider(self.fig.add_axes([0.07, 0.55, 0.12, 0.03]),
                          "Lobos", 10, 60, valinit=30, valstep=2)
        self.s_t = Slider(self.fig.add_axes([0.07, 0.50, 0.12, 0.03]),
                          "Iter.", 100, 1000, valinit=500, valstep=50)
        self.s_s = Slider(self.fig.add_axes([0.07, 0.45, 0.12, 0.03]),
                          "Semilla", 0, 29, valinit=0, valstep=1)
        self.boton = Button(self.fig.add_axes([0.04, 0.36, 0.14, 0.06]), "Ejecutar")
        self.boton.on_clicked(self.ejecutar)
        self.texto = self.fig.text(0.02, 0.32, "", va="top", family="monospace",
                                   fontsize=8)

    def ejecutar(self, _evento=None, pausa=0.001):
        """Corre el algoritmo con los controles actuales y anima el resultado."""
        nombre = self.r_prob.value_selected
        pf = float(self.r_pf.value_selected)
        n, t_max, semilla = int(self.s_n.val), int(self.s_t.val), int(self.s_s.val)
        problema, lb, ub = PROBLEMAS[nombre]
        fotos = []

        def guardar(t, X, lideres):
            """Guarda una foto de la manada cada cierto numero de generaciones."""
            if t % max(1, t_max // 50) == 0:
                fotos.append((t, X.copy(), lideres.copy()))

        self.texto.set_text("Ejecutando...")
        plt.pause(pausa)
        r = gwo_sr(nombre, pf, n, t_max, semilla, al_iterar=guardar)
        h = r["hist"]

        for t, X, lideres in fotos:
            self.dibujar(h, t, X, lideres, problema, lb, ub, nombre, pf)
            plt.pause(pausa)

        if r["mejor_x"] is None:
            reporte = "No se encontró\nninguna solución factible."
        else:
            reporte = f"Mejor factible:\nf(x) = {r['mejor_f']:.6f}\n" + "\n".join(
                f"{k} = {v:.5f}" for k, v in zip(NOMBRES[nombre], r["mejor_x"]))
            g = problema(r["mejor_x"])[1]
            reporte += "\n\n" + "\n".join(f"g{i+1} = {v:.3g}" for i, v in enumerate(g))
        self.texto.set_text(reporte + f"\n\nFactibles al final: "
                            f"{r['factibles_final']}/{n}")
        self.fig.canvas.draw_idle()

    def dibujar(self, h, t, X, lideres, problema, lb, ub, nombre, pf):
        """Actualiza las tres graficas hasta la generacion t."""
        gen = np.arange(t + 1)
        alfa, phi = h["alfa_f"][: t + 1], h["alfa_phi"][: t + 1]
        ax = self.ax_conv
        ax.clear()
        ax.plot(gen, alfa, lw=1, label="alfa")
        ax.plot(gen[phi > 0], alfa[phi > 0], "rx", ms=4, label="alfa no factible")
        ax.plot(gen, h["mejor_factible"][: t + 1], "g--", lw=1,
                label="mejor factible")
        ax.set_yscale("log")
        ax.set_title(f"Convergencia: {nombre}, Pf = {pf}, generación {t}")
        ax.legend(loc="upper right", fontsize=8)

        ax = self.ax_fact
        ax.clear()
        ax.plot(gen, h["pct_factibles"][: t + 1], lw=1)
        ax.set_ylim(-2, 102)
        ax.set_title("% de lobos factibles")

        ax = self.ax_mana
        ax.clear()
        phi_m = evaluar(problema, X)[1]
        ax.scatter(*X[phi_m == 0][:, :2].T, s=14, c="green", label="factible")
        ax.scatter(*X[phi_m > 0][:, :2].T, s=14, c="red", marker="x",
                   label="no factible")
        ax.scatter(*lideres[:, :2].T, s=90, facecolors="none", edgecolors="black",
                   label="α, β, δ")
        ax.set_xlim(lb[0], ub[0])
        ax.set_ylim(lb[1], ub[1])
        ax.set_title(f"Manada ({NOMBRES[nombre][0]} vs {NOMBRES[nombre][1]})")
        ax.legend(loc="upper right", fontsize=7)


if __name__ == "__main__":
    app = Interfaz()
    plt.show()
