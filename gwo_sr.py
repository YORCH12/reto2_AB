"""Grey Wolf Optimizer (GWO) con jerarquias estocasticas (Runarsson y Yao, 2000).

Reto 2 - Manejo de restricciones en optimizacion continua.
Algoritmos Bioinspirados, ESCOM-IPN.

El GWO es el de Mirjalili et al. (2014). El unico cambio es la forma de elegir a
los lideres alfa, beta y delta: en lugar de ordenar solo por aptitud, se ordena
con jerarquias estocasticas.
"""
import numpy as np


# ---------------------------------------------------------------------------
# Problemas de prueba: cada funcion devuelve (f(x), [g_1(x), ..., g_m(x)])
# ---------------------------------------------------------------------------
def resorte(x):
    """Diseno de un resorte de compresion.

    x = [d, D, n]: diametro del alambre, diametro medio de la espira y numero
    de espiras activas. Restricciones de la forma g_i(x) <= 0.
    """
    d, D, n = x
    f = (n + 2.0) * D * d ** 2
    den = 12566.0 * (D * d ** 3 - d ** 4)
    # Si D == d el denominador es cero: se trata como una violacion muy grande.
    cortante = (4.0 * D ** 2 - d * D) / den if den != 0.0 else 1e12
    g = [
        1.0 - (D ** 3 * n) / (71785.0 * d ** 4),
        cortante + 1.0 / (5108.0 * d ** 2) - 1.0,
        1.0 - 140.45 * d / (D ** 2 * n),
        (d + D) / 1.5 - 1.0,
    ]
    return f, g


def viga(x):
    """Diseno de una viga soldada.

    x = [h, l, t, b]: altura de la soldadura, longitud de la soldadura, altura
    de la viga y ancho de la viga. Restricciones de la forma g_i(x) <= 0.
    """
    x1, x2, x3, x4 = x
    P, L, E, G = 6000.0, 14.0, 30e6, 12e6
    TAU_MAX, SIGMA_MAX, DELTA_MAX = 13600.0, 30000.0, 0.25

    f = 1.10471 * x1 ** 2 * x2 + 0.04811 * x3 * x4 * (14.0 + x2)

    tau1 = P / (np.sqrt(2.0) * x1 * x2)                       # tau'
    M = P * (L + x2 / 2.0)
    R = np.sqrt(x2 ** 2 / 4.0 + (x1 + x3) ** 2 / 4.0)
    J = 2.0 * (np.sqrt(2.0) * x1 * x2 * (x2 ** 2 / 12.0 + (x1 + x3) ** 2 / 4.0))
    tau2 = M * R / J                                          # tau''
    tau = np.sqrt(tau1 ** 2 + 2.0 * tau1 * tau2 * x2 / (2.0 * R) + tau2 ** 2)
    sigma = 6.0 * P * L / (x4 * x3 ** 2)
    delta = 4.0 * P * L ** 3 / (E * x3 ** 3 * x4)
    Pc = (4.013 * E * np.sqrt(x3 ** 2 * x4 ** 6 / 36.0) / L ** 2) * (
        1.0 - (x3 / (2.0 * L)) * np.sqrt(E / (4.0 * G)))

    g = [
        tau - TAU_MAX,
        sigma - SIGMA_MAX,
        x1 - x4,
        0.10471 * x1 ** 2 + 0.04811 * x3 * x4 * (14.0 + x2) - 5.0,
        0.125 - x1,
        delta - DELTA_MAX,
        P - Pc,
    ]
    return f, g


# Nombre -> (funcion, limite inferior, limite superior)
PROBLEMAS = {
    "resorte": (resorte, np.array([0.05, 0.25, 2.0]), np.array([2.0, 1.30, 15.0])),
    "viga": (viga, np.array([0.1, 0.1, 0.1, 0.1]), np.array([2.0, 10.0, 10.0, 2.0])),
}


# ---------------------------------------------------------------------------
# Manejo de restricciones
# ---------------------------------------------------------------------------
def violacion(g):
    """Grado de violacion phi(x) = suma de max(0, g_i(x))^2."""
    return float(sum(max(0.0, gi) ** 2 for gi in g))


def evaluar(problema, X):
    """Evalua todos los lobos. Devuelve los arreglos de f(x) y phi(x)."""
    f = np.empty(len(X))
    phi = np.empty(len(X))
    for i, x in enumerate(X):
        f[i], g = problema(x)
        phi[i] = violacion(g)
    return f, phi


def jerarquia_estocastica(f, phi, pf, rng):
    """Ordena individuos con jerarquias estocasticas (tipo burbuja).

    Si ambos vecinos son factibles, o si u < pf, se comparan por f(x); en caso
    contrario se comparan por phi(x). Devuelve los indices del mejor al peor.
    """
    n = len(f)
    orden = rng.permutation(n).tolist()      # ranking inicial aleatorio
    f, phi = f.tolist(), phi.tolist()
    for _ in range(n):                       # a lo mas n barridos
        u = rng.random(n - 1).tolist()
        hubo_intercambio = False
        for j in range(n - 1):
            a, b = orden[j], orden[j + 1]
            if (phi[a] == 0.0 and phi[b] == 0.0) or u[j] < pf:
                intercambiar = f[a] > f[b]
            else:
                intercambiar = phi[a] > phi[b]
            if intercambiar:
                orden[j], orden[j + 1] = b, a
                hubo_intercambio = True
        if not hubo_intercambio:
            break
    return np.array(orden)


# ---------------------------------------------------------------------------
# Grey Wolf Optimizer
# ---------------------------------------------------------------------------
def mover_lobo(x, lideres, a, rng):
    """Nueva posicion de un lobo: promedio de los movimientos hacia los lideres."""
    nueva = np.zeros_like(x)
    for lider in lideres:
        A = 2.0 * a * rng.random(x.size) - a
        C = 2.0 * rng.random(x.size)
        D = np.abs(C * lider - x)
        nueva += lider - A * D
    return nueva / 3.0


def gwo_sr(nombre, pf=0.45, n_lobos=30, t_max=500, semilla=0, al_iterar=None):
    """Ejecuta el GWO con jerarquias estocasticas sobre un problema.

    nombre    : "resorte" o "viga"
    pf        : probabilidad de comparar por f(x) a individuos no factibles
    al_iterar : funcion opcional (t, X, lideres) para dibujar el avance

    Devuelve un diccionario con la mejor solucion factible encontrada y los
    historiales por generacion.
    """
    problema, lb, ub = PROBLEMAS[nombre]
    rng = np.random.default_rng(semilla)
    X = lb + rng.random((n_lobos, lb.size)) * (ub - lb)
    f, phi = evaluar(problema, X)

    mejor_x, mejor_f = None, np.inf          # mejor solucion FACTIBLE hallada
    hist = {"alfa_f": [], "alfa_phi": [], "pct_factibles": [], "mejor_factible": []}

    # Jerarquia inicial de la manada
    idx = jerarquia_estocastica(f, phi, pf, rng)[:3]
    lid_x, lid_f, lid_phi = X[idx].copy(), f[idx].copy(), phi[idx].copy()

    for t in range(t_max + 1):
        factibles = phi == 0.0
        if factibles.any():
            i = np.flatnonzero(factibles)[np.argmin(f[factibles])]
            if f[i] < mejor_f:
                mejor_f, mejor_x = float(f[i]), X[i].copy()

        hist["alfa_f"].append(float(lid_f[0]))
        hist["alfa_phi"].append(float(lid_phi[0]))
        hist["pct_factibles"].append(100.0 * factibles.mean())
        hist["mejor_factible"].append(mejor_f)
        if al_iterar is not None:
            al_iterar(t, X, lid_x)
        if t == t_max:
            break

        a = 2.0 - 2.0 * t / t_max            # decrece linealmente de 2 a 0
        for i in range(n_lobos):
            X[i] = np.clip(mover_lobo(X[i], lid_x, a, rng), lb, ub)
        f, phi = evaluar(problema, X)

        # Los lideres anteriores compiten con la nueva manada
        todos_x = np.vstack((lid_x, X))
        todos_f = np.concatenate((lid_f, f))
        todos_phi = np.concatenate((lid_phi, phi))
        idx = jerarquia_estocastica(todos_f, todos_phi, pf, rng)[:3]
        lid_x, lid_f, lid_phi = todos_x[idx], todos_f[idx], todos_phi[idx]

    return {
        "mejor_x": mejor_x,
        "mejor_f": mejor_f,
        "factibles_final": int((phi == 0.0).sum()),
        "hist": {k: np.array(v) for k, v in hist.items()},
    }


if __name__ == "__main__":
    for nombre in PROBLEMAS:
        r = gwo_sr(nombre, pf=0.45, semilla=0)
        print(nombre, r["mejor_f"], r["mejor_x"], "factibles:", r["factibles_final"])
