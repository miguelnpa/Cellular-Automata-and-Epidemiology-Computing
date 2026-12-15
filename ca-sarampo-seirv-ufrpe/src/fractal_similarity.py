"""
Cálculo de Dimensões Fractais de Similaridade para Padrões Epidêmicos em Autômatos Celulares:
- Dimensão de Contagem de Caixas de Kolmogorov (D_K)
- Dimensão de Informação de Shannon (D_I)

Base teórica:
Schiff, J. L. (2008). Cellular Automata: A Discrete View of the World. Wiley, Cap. 1, Secs. 1.5-1.6.
"""

from __future__ import annotations
import numpy as np


def compute_fractal_dimensions(
    binary_pattern: np.ndarray,
    box_sizes: tuple[int, ...] = (2, 4, 5, 8, 10, 16, 20),
) -> tuple[float, float, dict[str, np.ndarray | float]]:
    """
    Estima a Dimensão de Kolmogorov (D_K) e a Dimensão de Informação (D_I)
    da mancha acumulada de incidência epidêmica (células que passaram por E, I ou R).
    """
    L = binary_pattern.shape[0]
    total_mass = float(np.sum(binary_pattern))
    if total_mass <= 1.0:
        return (
            0.0,
            0.0,
            {
                "log_inv_b": np.array([]),
                "log_n_b": np.array([]),
                "slope": 0.0,
                "intercept": 0.0,
                "r2": 1.0,
            },
        )

    inv_b, n_b, info_ent = [], [], []
    for b in box_sizes:
        if L % b != 0:
            continue
        n_1d = L // b
        counts = binary_pattern.reshape(n_1d, b, n_1d, b).sum(axis=(1, 3)).ravel()
        occ = counts[counts > 0]
        inv_b.append(1.0 / b)
        n_b.append(len(occ))
        probs = occ / total_mass
        info_ent.append(-np.sum(probs * np.log2(probs)))

    log_inv_b = np.log2(inv_b)
    log_n_b = np.log2(n_b)
    slope_dk, intercept_dk = np.polyfit(log_inv_b, log_n_b, 1)
    slope_di, _ = np.polyfit(log_inv_b, np.array(info_ent), 1)
    pred = slope_dk * log_inv_b + intercept_dk
    denom = np.sum((log_n_b - np.mean(log_n_b)) ** 2)
    r2 = 1.0 - np.sum((log_n_b - pred) ** 2) / denom if denom > 0 else 1.0

    fit_info: dict[str, np.ndarray | float] = {
        "log_inv_b": log_inv_b,
        "log_n_b": log_n_b,
        "slope": float(slope_dk),
        "intercept": float(intercept_dk),
        "r2": float(r2),
    }
    return float(slope_dk), float(slope_di), fit_info
