# Reto 2: GWO con jerarquías estocásticas

Optimización con restricciones (resorte de compresión y viga soldada) usando
Grey Wolf Optimizer (Mirjalili et al., 2014) y Stochastic Ranking
(Runarsson y Yao, 2000).

Algoritmos Bioinspirados, ESCOM-IPN. Dra. Miriam Pescador Rojas.

Equipo: Mendoza Domingues Jorge Samuel, Quintero Mercado Nataly Mariel,
Reyna Juárez Javier.

## Instalación

Requiere Python 3.9 o superior. No hay que compilar nada.

    pip install -r requirements.txt

## Ejecución

| Comando                  | Qué hace                                                        |
|--------------------------|-----------------------------------------------------------------|
| `python gwo_sr.py`       | Una corrida de cada problema (Pf = 0.45, semilla 0)             |
| `python experimentos.py` | 30 corridas por problema y por Pf; tablas y gráficas en `resultados/` (unos minutos) |
| `python interfaz.py`     | Interfaz gráfica para elegir parámetros y ver la animación      |

## Archivos

- `gwo_sr.py`: problemas, jerarquías estocásticas y GWO.
- `experimentos.py`: protocolo experimental.
- `interfaz.py`: interfaz para la demostración.
- `resultados/`: salidas de `experimentos.py`.
