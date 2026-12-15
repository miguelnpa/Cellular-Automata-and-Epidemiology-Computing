"""
Motor Computacional do Modelo Compartimental SEIRV do Sarampo:
- Integração Contínua via Runge-Kutta de 4ª Ordem (EDO SEIRV)
- Autômato Celular Estocástico 2D Vetorizado (Moore k=8 e Von Neumann k=4)
- Regimes de Cobertura Vacinal Homogênea, Bolsões de Hesitação e Bloqueio Seletivo

Referências Teóricas:
- Keeling, M. J., & Rohani, P. (2008). Modeling Infectious Diseases in Humans and Animals.
- Schiff, J. L. (2008). Cellular Automata: A Discrete View of the World.
"""

from __future__ import annotations
import numpy as np
from scipy.signal import convolve2d

# Parâmetros epidemiológicos calibrados para o Sarampo (Morbillivirus)
DEFAULT_MEASLES_PARAMS = {
    "L": 80,                   # Dimensão da grade L x L (N = 6.400 indivíduos)
    "T": 140,                  # Horizonte temporal da simulação (dias)
    "sigma": 1.0 / 8.0,        # Taxa de progressão da latência (1/sigma = 8,0 dias)
    "gamma": 1.0 / 7.0,        # Taxa de recuperação infecciosa (1/gamma = 7,0 dias)
    "p_inf": 0.34,             # Probabilidade de transmissão por contato vizinho (Moore k=8)
    "vaccine_efficacy": 0.97,  # Eficácia vacinal da Tríplice Viral (2 doses = 97%)
}

MOORE_KERNEL = np.array(
    [[1, 1, 1],
     [1, 0, 1],
     [1, 1, 1]],
    dtype=np.int32,
)

VON_NEUMANN_KERNEL = np.array(
    [[0, 1, 0],
     [1, 0, 1],
     [0, 1, 0]],
    dtype=np.int32,
)


def compute_spatial_r0(p_inf: float = 0.34, gamma: float = 1.0 / 7.0, k_neighbors: int = 8) -> float:
    """Calcula o número básico de reprodução espacial R0_AC = [1 - (1 - p_inf)^k] / gamma."""
    return (1.0 - (1.0 - p_inf) ** k_neighbors) / gamma


def solve_seirv_ode_rk4(
    T: int = 140,
    dt: float = 0.25,
    R0: float | None = None,
    sigma: float = 1.0 / 8.0,
    gamma: float = 1.0 / 7.0,
    v_cov: float = 0.0,
    eff: float = 0.97,
    i0: float = 5.0 / 6400.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Integra o sistema compartimental determinístico SEIRV via Runge-Kutta de 4ª Ordem (RK4).

    Retorna:
        t_grid: vetor de tempos (dias)
        traj: matriz (passos, 5) com frações [S(t), E(t), I(t), R(t), V(t)]
    """
    if R0 is None:
        R0 = compute_spatial_r0(p_inf=0.34, gamma=gamma, k_neighbors=8)

    beta = R0 * gamma
    v_eff = v_cov * eff
    s0 = max(0.0, 1.0 - i0 - v_eff)
    y = np.array([s0, 0.0, i0, 0.0, v_eff], dtype=np.float64)

    steps = int(round(T / dt))
    t_grid = np.linspace(0.0, T, steps + 1)
    traj = np.zeros((steps + 1, 5), dtype=np.float64)
    traj[0] = y

    def deriv(state: np.ndarray) -> np.ndarray:
        S, E, I, R, V = state
        return np.array(
            [
                -beta * S * I,
                beta * S * I - sigma * E,
                sigma * E - gamma * I,
                gamma * I,
                0.0,
            ],
            dtype=np.float64,
        )

    for step in range(steps):
        k1 = deriv(y)
        k2 = deriv(y + 0.5 * dt * k1)
        k3 = deriv(y + 0.5 * dt * k2)
        k4 = deriv(y + dt * k3)
        y = np.maximum(0.0, y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))
        traj[step + 1] = y

    return t_grid, traj


def run_measles_ca(
    L: int = 80,
    T: int = 140,
    p_inf: float = 0.34,
    sigma: float = 1.0 / 8.0,
    gamma: float = 1.0 / 7.0,
    v_cov: float = 0.0,
    eff: float = 0.97,
    neighborhood: str = "moore",
    cluster_pockets: bool = False,
    reactive_ring: bool = False,
    i0: int = 5,
    seed: int = 42,
    record_snaps: list[int] | None = None,
) -> tuple[np.ndarray, dict[int, np.ndarray], np.ndarray]:
    """
    Executa a simulação estocástica 2D do Sarampo (Autômato Celular SEIRV).

    Estados celulares:
        0: Suscetível (S)
        1: Exposto em latência (E)
        2: Infectado transmissor (I)
        3: Recuperado com imunidade permanente (R)
        4: Vacinado imune (V)
    """
    rng = np.random.default_rng(seed)
    grid = np.zeros((L, L), dtype=np.int32)
    v_eff = v_cov * eff
    kernel = MOORE_KERNEL if neighborhood.lower() == "moore" else VON_NEUMANN_KERNEL

    if v_eff > 0.0:
        if cluster_pockets:
            # Dois bolsões comunitários de baixa cobertura conectados por corredor escolar
            yy, xx = np.ogrid[:L, :L]
            pocket1 = ((xx - 26) ** 2 + (yy - 28) ** 2) <= 14 ** 2
            pocket2 = ((xx - 54) ** 2 + (yy - 52) ** 2) <= 13 ** 2
            corridor = (
                (np.abs((xx - 26) - (yy - 28)) <= 2)
                & (xx >= 26) & (xx <= 54)
                & (yy >= 28) & (yy <= 52)
            )
            pockets = pocket1 | pocket2 | corridor
            outside = ~pockets
            n_target_v = int(round(v_eff * L * L))
            outside_idx = np.argwhere(outside)
            pocket_idx = np.argwhere(pockets)
            n_out = min(len(outside_idx), int(round(0.95 * len(outside_idx))))
            n_in = max(0, min(len(pocket_idx), n_target_v - n_out))
            if n_out > 0:
                chosen_out = outside_idx[rng.choice(len(outside_idx), size=n_out, replace=False)]
                grid[chosen_out[:, 0], chosen_out[:, 1]] = 4
            if n_in > 0:
                chosen_in = pocket_idx[rng.choice(len(pocket_idx), size=n_in, replace=False)]
                grid[chosen_in[:, 0], chosen_in[:, 1]] = 4
        else:
            n_vac = int(round(v_eff * L * L))
            all_idx = rng.choice(L * L, size=n_vac, replace=False)
            grid.ravel()[all_idx] = 4

    # Inoculação inicial dos casos índices
    c_r, c_c = (28, 26) if cluster_pockets else (L // 2, L // 2)
    candidates = [
        (c_r + dr, c_c + dc)
        for dr in range(-2, 3)
        for dc in range(-2, 3)
        if 0 <= c_r + dr < L and 0 <= c_c + dc < L and grid[c_r + dr, c_c + dc] == 0
    ]
    if len(candidates) < i0:
        s_coords = np.argwhere(grid == 0)
        chosen = s_coords[rng.choice(len(s_coords), size=min(i0, len(s_coords)), replace=False)]
        for r, col in chosen:
            grid[r, col] = 2
    else:
        for r, col in candidates[:i0]:
            grid[r, col] = 2

    hist = np.zeros((T + 1, 5), dtype=np.float64)
    for s in range(5):
        hist[0, s] = np.sum(grid == s) / (L * L)

    footprint = np.isin(grid, [1, 2, 3]).astype(np.int32)
    snaps: dict[int, np.ndarray] = {}
    if record_snaps and 0 in record_snaps:
        snaps[0] = grid.copy()

    ring_triggered = False
    for t in range(1, T + 1):
        inf_mask = (grid == 2).astype(np.int32)
        k_inf = convolve2d(inf_mask, kernel, mode="same", boundary="fill", fillvalue=0)

        # Bloqueio vacinal seletivo (ring vaccination) em raio de 4 células ao detectar >= 12 casos
        if reactive_ring and (not ring_triggered) and np.sum(grid == 2) >= 12:
            ring_triggered = True
            dist_inf = convolve2d(
                inf_mask, np.ones((9, 9), dtype=np.int32), mode="same", boundary="fill", fillvalue=0
            )
            ring_candidates = (grid == 0) & (dist_inf > 0)
            u_ring = rng.random((L, L))
            grid[ring_candidates & (u_ring < 0.80 * eff)] = 4

        p_expose = 1.0 - (1.0 - p_inf) ** k_inf
        u_inf = rng.random((L, L))
        u_lat = rng.random((L, L))
        u_rec = rng.random((L, L))

        new_grid = grid.copy()
        new_grid[(grid == 0) & (u_inf < p_expose)] = 1
        new_grid[(grid == 1) & (u_lat < sigma)] = 2
        new_grid[(grid == 2) & (u_rec < gamma)] = 3

        grid = new_grid
        footprint = np.maximum(footprint, np.isin(grid, [1, 2, 3]).astype(np.int32))
        for s in range(5):
            hist[t, s] = np.sum(grid == s) / (L * L)
        if record_snaps and t in record_snaps:
            snaps[t] = grid.copy()

    return hist, snaps, footprint
