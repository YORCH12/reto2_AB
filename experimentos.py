"""Experimentos del Reto 2: 30 ejecuciones por problema y por valor de Pf.

Genera las tablas (CSV), un resumen en JSON y las graficas en ./resultados
Uso:  python experimentos.py
"""
import csv
import json
import os
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gwo_sr import PROBLEMAS, gwo_sr

PFS = [0.2, 0.45, 0.8]
SEMILLAS = range(30)          # una semilla distinta por ejecucion
N_LOBOS, T_MAX = 30, 500
SALIDA = "resultados"
COLOR = {0.2: "tab:blue", 0.45: "tab:green", 0.8: "tab:red"}


def _correr(args):
    """Una ejecucion independiente (se usa para repartir el trabajo)."""
    nombre, pf, n_lobos, t_max, semilla = args
    return gwo_sr(nombre, pf=pf, n_lobos=n_lobos, t_max=t_max, semilla=semilla)


def corrida_mediana(corridas):
    """Indice de la ejecucion mediana segun la mejor aptitud factible.

    Las ejecuciones sin solucion factible (inf) quedan al final.
    """
    orden = np.argsort([c["mejor_f"] for c in corridas], kind="stable")
    return int(orden[(len(corridas) - 1) // 2])


def resumen(corridas):
    """Estadisticas de un conjunto de ejecuciones."""
    f = np.array([c["mejor_f"] for c in corridas])
    ok = f[np.isfinite(f)]
    fact = np.array([c["factibles_final"] for c in corridas])
    return {
        "con_factible": int(ok.size),
        "media": float(ok.mean()) if ok.size else None,
        "desv": float(ok.std(ddof=1)) if ok.size > 1 else None,
        "mejor": float(ok.min()) if ok.size else None,
        "mediana": float(np.median(ok)) if ok.size else None,
        "peor": float(ok.max()) if ok.size else None,
        "factibles_media": float(fact.mean()),
        "factibles_total": int(fact.sum()),
    }


def graficas(datos):
    """Crea las graficas de convergencia, de factibilidad y de cajas."""
    for nombre in PROBLEMAS:
        # Comparativa de Pf: mejor individuo (alfa) de la ejecucion mediana
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for pf in PFS:
            h = datos[nombre, pf][corrida_mediana(datos[nombre, pf])]["hist"]
            t = np.arange(len(h["alfa_f"]))
            ax.plot(t, h["alfa_f"], color=COLOR[pf], lw=1.1, label=f"$P_f$ = {pf}")
            nf = h["alfa_phi"] > 0
            ax.plot(t[nf], h["alfa_f"][nf], "x", color=COLOR[pf], ms=3.5, alpha=0.7)
        ax.plot([], [], "kx", ms=4, label="alfa no factible")
        ax.set_yscale("log")
        ax.set_xlabel("Generación")
        ax.set_ylabel("f(x) del mejor individuo (escala log)")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(f"{SALIDA}/conv_{nombre}.pdf")
        plt.close(fig)

    # Una grafica por caso (problema, Pf)
    fig, axs = plt.subplots(2, 3, figsize=(10, 5.6))
    for fila, nombre in zip(axs, PROBLEMAS):
        for ax, pf in zip(fila, PFS):
            h = datos[nombre, pf][corrida_mediana(datos[nombre, pf])]["hist"]
            t = np.arange(len(h["alfa_f"]))
            ax.plot(t, h["alfa_f"], color=COLOR[pf], lw=1)
            nf = h["alfa_phi"] > 0
            ax.plot(t[nf], h["alfa_f"][nf], "x", color="k", ms=3, alpha=0.6)
            ax.set_yscale("log")
            ax.set_title(f"{nombre.capitalize()}, $P_f$ = {pf}", fontsize=10)
            ax.set_xlabel("Generación", fontsize=8)
            ax.tick_params(labelsize=7, which="both")
            ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{SALIDA}/casos.pdf")
    plt.close(fig)

    # Porcentaje de individuos factibles por generacion (ejecucion mediana)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, nombre in zip(axs, PROBLEMAS):
        for pf in PFS:
            h = datos[nombre, pf][corrida_mediana(datos[nombre, pf])]["hist"]
            ax.plot(h["pct_factibles"], color=COLOR[pf], lw=0.9, label=f"$P_f$ = {pf}")
        ax.set_title(nombre.capitalize())
        ax.set_xlabel("Generación")
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("% de lobos factibles")
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{SALIDA}/factibles.pdf")
    plt.close(fig)

    # Dispersion de las 30 ejecuciones
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, nombre in zip(axs, PROBLEMAS):
        cajas = [[c["mejor_f"] for c in datos[nombre, pf] if np.isfinite(c["mejor_f"])]
                 for pf in PFS]
        ax.boxplot(cajas)
        ax.set_xticklabels([f"{pf}\n(n={len(c)})" for pf, c in zip(PFS, cajas)])
        ax.set_yscale("log")
        ax.set_title(nombre.capitalize())
        ax.set_xlabel("$P_f$")
        ax.grid(alpha=0.3, which="both")
    axs[0].set_ylabel("Mejor f(x) factible")
    fig.tight_layout()
    fig.savefig(f"{SALIDA}/cajas.pdf")
    plt.close(fig)


def espacio_factible(muestras=1_000_000, semilla=123):
    """Estima por muestreo uniforme que fraccion del espacio es factible."""
    rng = np.random.default_rng(semilla)
    salida = {}
    for nombre, (prob, lb, ub) in PROBLEMAS.items():
        X = lb + rng.random((muestras, lb.size)) * (ub - lb)
        g = np.array(prob(X.T)[1]) if nombre == "viga" else None
        if g is None:                       # el resorte tiene un "if" escalar
            d, D, n = X.T
            g = np.array([
                1 - D ** 3 * n / (71785 * d ** 4),
                (4 * D ** 2 - d * D) / (12566 * (D * d ** 3 - d ** 4))
                + 1 / (5108 * d ** 2) - 1,
                1 - 140.45 * d / (D ** 2 * n),
                (d + D) / 1.5 - 1])
        salida[nombre] = {
            "factible_pct": float(100 * np.all(g <= 0, axis=0).mean()),
            "cumple_por_restriccion_pct": [float(100 * (gi <= 0).mean()) for gi in g],
        }
    return salida


def main():
    """Corre todos los experimentos y guarda tablas, resumen y graficas."""
    os.makedirs(SALIDA, exist_ok=True)
    datos, info = {}, {"casos": {}, "sensibilidad": []}
    with Pool() as pool:
        for nombre in PROBLEMAS:
            for pf in PFS:
                datos[nombre, pf] = pool.map(
                    _correr, [(nombre, pf, N_LOBOS, T_MAX, s) for s in SEMILLAS])
                r = resumen(datos[nombre, pf])
                i = corrida_mediana(datos[nombre, pf])
                c = datos[nombre, pf][i]
                h = c["hist"]
                r["semilla_mediana"] = i
                r["mediana_run_f"] = c["mejor_f"]
                r["mediana_run_pct"] = {t: float(h["pct_factibles"][t])
                                        for t in (0, 10, 50, 100, 200, 300, 400, 500)}
                r["mediana_run_pct_promedio"] = float(h["pct_factibles"].mean())
                r["alfa_final_factible"] = int(sum(
                    x["hist"]["alfa_phi"][-1] == 0 for x in datos[nombre, pf]))
                validas = [x for x in datos[nombre, pf] if x["mejor_x"] is not None]
                if validas:
                    best = min(validas, key=lambda x: x["mejor_f"])
                    r["mejor_x"] = best["mejor_x"].tolist()
                    r["mejor_g"] = [float(v) for v in PROBLEMAS[nombre][0](best["mejor_x"])[1]]
                info["casos"][f"{nombre}_{pf}"] = r
                print(nombre, pf, r["media"], r["desv"], r["con_factible"])

        # Justificacion de parametros: otros tamanos de manada e iteraciones
        for nombre in PROBLEMAS:
            for n_lobos in (30, 50):
                for t_max in (250, 500, 1000):
                    res = resumen(pool.map(
                        _correr, [(nombre, 0.45, n_lobos, t_max, s) for s in SEMILLAS]))
                    info["sensibilidad"].append(
                        {"problema": nombre, "N": n_lobos, "Tmax": t_max, **res})

    info["espacio"] = espacio_factible()
    graficas(datos)

    with open(f"{SALIDA}/resumen.json", "w") as fh:
        json.dump(info, fh, indent=1)
    with open(f"{SALIDA}/tabla_resultados.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Problema", "Pf", "Optimo_prom", "Desv_std", "Factibles_prom",
                    "Corridas_con_factible"])
        for nombre in PROBLEMAS:
            for pf in PFS:
                r = info["casos"][f"{nombre}_{pf}"]
                w.writerow([nombre, pf, r["media"], r["desv"], r["factibles_media"],
                            r["con_factible"]])
    # Porcentaje de factibles e infactibles en CADA generacion (ejecucion mediana)
    with open(f"{SALIDA}/factibles_mediana.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Problema", "Pf", "generacion", "pct_factibles", "pct_infactibles"])
        for (nombre, pf), corridas in datos.items():
            pct = corridas[corrida_mediana(corridas)]["hist"]["pct_factibles"]
            for t, p in enumerate(pct):
                w.writerow([nombre, pf, t, round(float(p), 2), round(100 - float(p), 2)])
    with open(f"{SALIDA}/ejecuciones.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Problema", "Pf", "semilla", "mejor_f_factible", "factibles_final", "x"])
        for (nombre, pf), corridas in datos.items():
            for s, c in zip(SEMILLAS, corridas):
                x = "" if c["mejor_x"] is None else " ".join(f"{v:.8f}" for v in c["mejor_x"])
                w.writerow([nombre, pf, s, c["mejor_f"], c["factibles_final"], x])


if __name__ == "__main__":
    main()
