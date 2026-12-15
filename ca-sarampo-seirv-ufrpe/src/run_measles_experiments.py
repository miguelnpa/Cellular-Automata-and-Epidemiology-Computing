"""
Pipeline Experimental Monte Carlo e Geração de Artefatos Científicos — Sarampo SEIRV.
Executa os 6 cenários de controle vacinal (n=25 réplicas), a varredura de percolação
vacinal (0% a 95%), exporta tabelas CSV e gera as 3 figuras de alta resolução (300 DPI).
"""

from __future__ import annotations
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measles_seirv_model import (
    DEFAULT_MEASLES_PARAMS,
    compute_spatial_r0,
    solve_seirv_ode_rk4,
    run_measles_ca,
)
from fractal_similarity import compute_fractal_dimensions


def main() -> None:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    L = DEFAULT_MEASLES_PARAMS["L"]
    T = DEFAULT_MEASLES_PARAMS["T"]
    p_inf = DEFAULT_MEASLES_PARAMS["p_inf"]
    sigma = DEFAULT_MEASLES_PARAMS["sigma"]
    gamma = DEFAULT_MEASLES_PARAMS["gamma"]
    eff = DEFAULT_MEASLES_PARAMS["vaccine_efficacy"]

    R0_SPATIAL = compute_spatial_r0(p_inf=p_inf, gamma=gamma, k_neighbors=8)
    PC_HERD = 1.0 - 1.0 / R0_SPATIAL

    print(f"R0 Espacial Sarampo (Moore k=8): {R0_SPATIAL:.2f} | Limiar Imunidade Coletiva pc: {PC_HERD*100:.1f}%")

    scenarios = [
        ("C1: Base Sem Vacina (v = 0%)",          dict(v_cov=0.00, cluster_pockets=False, reactive_ring=False)),
        ("C2: Cobertura Subótima (v = 70%)",      dict(v_cov=0.70, cluster_pockets=False, reactive_ring=False)),
        ("C3: Bolsões Hesitação (v = 80%)",       dict(v_cov=0.80, cluster_pockets=True,  reactive_ring=False)),
        ("C4: Cobertura Homogênea (v = 85%)",     dict(v_cov=0.85, cluster_pockets=False, reactive_ring=False)),
        ("C5: Bloqueio Seletivo + Vac (v = 85%)", dict(v_cov=0.85, cluster_pockets=False, reactive_ring=True)),
        ("C6: Meta OMS Tríplice Viral (v = 95%)", dict(v_cov=0.95, cluster_pockets=False, reactive_ring=False)),
    ]

    mc_summary = {}
    rows_mc = []
    for name, cfg in scenarios:
        hists, peaks, tpeaks, attacks, dks, dis = [], [], [], [], [], []
        for r in range(25):
            h, _, fp = run_measles_ca(L=L, T=T, p_inf=p_inf, sigma=sigma, gamma=gamma, eff=eff, seed=200 + r, **cfg)
            hists.append(h)
            pk_t = int(np.argmax(h[:, 2]))
            peaks.append(h[pk_t, 2] * 100.0)
            tpeaks.append(pk_t)
            s0_frac = max(0.01, h[0, 0] + h[0, 2])
            attacks.append(((h[-1, 1] + h[-1, 2] + h[-1, 3]) / s0_f) * 100.0 if (s0_f := s0_frac) else 0.0)
            dk, di, _ = compute_fractal_dimensions(fp)
            dks.append(dk)
            dis.append(di)

        hists_arr = np.array(hists)
        mc_summary[name] = {
            "mean": hists_arr.mean(axis=0),
            "std": hists_arr.std(axis=0),
            "peak_m": float(np.mean(peaks)),
            "peak_s": float(np.std(peaks)),
            "tpeak_m": float(np.mean(tpeaks)),
            "tpeak_s": float(np.std(tpeaks)),
            "att_m": float(np.mean(attacks)),
            "att_s": float(np.std(attacks)),
            "dk_m": float(np.mean(dks)),
            "dk_s": float(np.std(dks)),
            "di_m": float(np.mean(dis)),
            "di_s": float(np.std(dis)),
        }
        st = mc_summary[name]
        rows_mc.append({
            "Cenario": name,
            "Cobertura_Vacinal_Pct": round(cfg["v_cov"] * 100, 1),
            "Distribuicao": "Bolsões" if cfg["cluster_pockets"] else ("Bloqueio Seletivo" if cfg["reactive_ring"] else "Homogênea"),
            "Pico_Infectados_Media_Pct": round(st["peak_m"], 2),
            "Pico_Infectados_DP_Pct": round(st["peak_s"], 2),
            "Dia_Pico_Media": round(st["tpeak_m"], 1),
            "Taxa_Ataque_Suscetiveis_Media_Pct": round(st["att_m"], 1),
            "Taxa_Ataque_Suscetiveis_DP_Pct": round(st["att_s"], 1),
            "Dimensao_Kolmogorov_DK_Media": round(st["dk_m"], 3),
            "Dimensao_Kolmogorov_DK_DP": round(st["dk_s"], 3),
            "Dimensao_Informacao_DI_Media": round(st["di_m"], 3),
        })
        print(
            f"{name:38s} | Pico I: {st['peak_m']:5.2f}±{st['peak_s']:4.2f}% (t={st['tpeak_m']:4.1f}d) | "
            f"Ataque Susc.: {st['att_m']:5.1f}±{st['att_s']:4.1f}% | D_K: {st['dk_m']:.3f} | D_I: {st['di_m']:.3f}"
        )

    pd.DataFrame(rows_mc).to_csv(os.path.join(results_dir, "tabela_cenarios_monte_carlo.csv"), index=False)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "legend.fontsize": 7.6,
    })

    # --- FIGURA 1: Dinâmica Espacial (t = 25d e t = 85d) ---
    _, snaps_c1, _ = run_measles_ca(L=L, T=90, v_cov=0.00, seed=42, record_snaps=[25, 85])
    _, snaps_c2, _ = run_measles_ca(L=L, T=90, v_cov=0.70, seed=42, record_snaps=[25, 85])
    _, snaps_c3, _ = run_measles_ca(L=L, T=90, v_cov=0.80, cluster_pockets=True, seed=42, record_snaps=[25, 85])
    _, snaps_c6, _ = run_measles_ca(L=L, T=90, v_cov=0.95, seed=42, record_snaps=[25, 85])

    cmap = ListedColormap(["#F1F5F9", "#F59E0B", "#DC2626", "#2563EB", "#10B981"])
    fig, axes = plt.subplots(2, 4, figsize=(11.8, 6.2), constrained_layout=True)

    cols = [
        ("(a) C1: Base (v = 0%)", snaps_c1),
        ("(b) C2: Subótima (v = 70%)", snaps_c2),
        ("(c) C3: Bolsões (v = 80%)", snaps_c3),
        ("(d) C6: Meta OMS (v = 95%)", snaps_c6),
    ]
    for idx, (title, sn) in enumerate(cols):
        axes[0, idx].imshow(sn[25], cmap=cmap, vmin=0, vmax=4, interpolation="nearest")
        axes[0, idx].set_title(title)
        axes[0, idx].set_xticks([]); axes[0, idx].set_yticks([])

        axes[1, idx].imshow(sn[85], cmap=cmap, vmin=0, vmax=4, interpolation="nearest")
        axes[1, idx].set_xticks([]); axes[1, idx].set_yticks([])

    axes[0, 0].set_ylabel("t = 25 dias (Expansão)", fontweight="bold")
    axes[1, 0].set_ylabel("t = 85 dias (Desfecho)", fontweight="bold")

    legend_patches = [
        Patch(facecolor="#F1F5F9", edgecolor="#94A3B8", label="Suscetível (S)"),
        Patch(facecolor="#F59E0B", edgecolor="#B45309", label="Exposto Latente (E)"),
        Patch(facecolor="#DC2626", edgecolor="#991B1B", label="Infectado (I)"),
        Patch(facecolor="#2563EB", edgecolor="#1E40AF", label="Recuperado (R)"),
        Patch(facecolor="#10B981", edgecolor="#047857", label="Vacinado Imune (V)"),
    ]
    fig.legend(handles=legend_patches, loc="lower center", ncol=5, frameon=True,
               bbox_to_anchor=(0.5, -0.02), fontsize=8.8)
    fig.suptitle("Propagação Espacial do Sarampo (Modelo SEIRV 80 × 80) sob Diferentes Regimes de Cobertura Vacinal",
                 fontsize=11.0, fontweight="bold")
    fig.savefig(os.path.join(results_dir, "fig1_sarampo_dinamica_espacial.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- FIGURA 2: Curvas Epidêmicas SEIRV (EDO RK4 vs. AC) ---
    t_ode, ode_base = solve_seirv_ode_rk4(T=T, dt=0.25, R0=R0_SPATIAL, sigma=sigma, gamma=gamma, v_cov=0.0)
    t_ca = np.arange(T + 1)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.2), constrained_layout=True)

    ax = axes[0]
    st_c1 = mc_summary["C1: Base Sem Vacina (v = 0%)"]
    ax.plot(t_ode, ode_base[:, 0] * 100, color="#2563EB", ls="--", lw=1.6, label="EDO Suscetíveis S(t)")
    ax.plot(t_ode, ode_base[:, 1] * 100, color="#D97706", ls="--", lw=1.6, label="EDO Expostos E(t)")
    ax.plot(t_ode, ode_base[:, 2] * 100, color="#DC2626", ls="--", lw=1.8, label="EDO Infectados I(t)")
    ax.plot(t_ca, st_c1["mean"][:, 0] * 100, color="#2563EB", lw=2.0, label="AC Suscetíveis S(t)")
    ax.plot(t_ca, st_c1["mean"][:, 1] * 100, color="#D97706", lw=2.0, label="AC Expostos E(t) [8d]")
    ax.plot(t_ca, st_c1["mean"][:, 2] * 100, color="#DC2626", lw=2.2, label="AC Infectados I(t) [7d]")
    ax.fill_between(t_ca, np.maximum(0, (st_c1["mean"][:, 2] - st_c1["std"][:, 2]) * 100),
                    (st_c1["mean"][:, 2] + st_c1["std"][:, 2]) * 100, color="#DC2626", alpha=0.16)
    ax.set_title("(a) Dinâmica Compartimental SEIRV: EDO vs. Autômato Celular")
    ax.set_xlabel("Tempo (dias)")
    ax.set_ylabel("Fração da População [%]")
    ax.set_ylim(-2, 102)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="center right", fontsize=7.2)

    ax = axes[1]
    series_cfg = [
        ("C1: Base Sem Vacina (v = 0%)",          "#DC2626", "-"),
        ("C2: Cobertura Subótima (v = 70%)",      "#D97706", "-"),
        ("C3: Bolsões Hesitação (v = 80%)",       "#7C3AED", "-."),
        ("C4: Cobertura Homogênea (v = 85%)",     "#0284C7", "-"),
        ("C5: Bloqueio Seletivo + Vac (v = 85%)", "#059669", "--"),
        ("C6: Meta OMS Tríplice Viral (v = 95%)", "#111827", ":"),
    ]
    for lbl, col, ls in series_cfg:
        st = mc_summary[lbl]
        ax.plot(t_ca, st["mean"][:, 2] * 100, color=col, lw=2.0, ls=ls, label=lbl)
        ax.fill_between(t_ca, np.maximum(0, (st["mean"][:, 2] - st["std"][:, 2]) * 100),
                        (st["mean"][:, 2] + st["std"][:, 2]) * 100, color=col, alpha=0.10)
    ax.set_title("(b) Prevalência de Infectados I(t) sob Intervenções Vacinais")
    ax.set_xlabel("Tempo (dias)")
    ax.set_ylabel("Prevalência de Infectados I(t) [%]")
    ax.set_ylim(-0.5, 29)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.3)

    fig.suptitle(f"Curvas Temporais do Sarampo (SEIRV): Efeito da Latência (8d) e da Estrutura Espacial (R₀ = {R0_SPATIAL:.2f})",
                 fontsize=11.0, fontweight="bold")
    fig.savefig(os.path.join(results_dir, "fig2_sarampo_curvas_seirv.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- FIGURA 3: Dimensão Fractal e Percolação de Imunidade ---
    _, _, fp_c1 = run_measles_ca(L=L, T=T, v_cov=0.00, seed=42)
    _, _, fp_c2 = run_measles_ca(L=L, T=T, v_cov=0.70, seed=42)
    _, _, fp_c3 = run_measles_ca(L=L, T=T, v_cov=0.80, cluster_pockets=True, seed=42)

    _, _, fit_c1 = compute_fractal_dimensions(fp_c1)
    _, _, fit_c2 = compute_fractal_dimensions(fp_c2)
    _, _, fit_c3 = compute_fractal_dimensions(fp_c3)

    v_sweep = np.linspace(0.0, 0.95, 20)
    att_m, att_s, dk_m, dk_s, di_m = [], [], [], [], []
    rows_sweep = []
    for v in v_sweep:
        a_list, k_list, i_list = [], [], []
        for r in range(15):
            h, _, fp = run_measles_ca(L=L, T=T, v_cov=float(v), seed=400 + r)
            s0_f = max(0.01, h[0, 0] + h[0, 2])
            a_list.append(((h[-1, 1] + h[-1, 2] + h[-1, 3]) / s0_f) * 100.0)
            dk, di, _ = compute_fractal_dimensions(fp)
            k_list.append(dk); i_list.append(di)
        att_m.append(float(np.mean(a_list))); att_s.append(float(np.std(a_list)))
        dk_m.append(float(np.mean(k_list)));  dk_s.append(float(np.std(k_list)))
        di_m.append(float(np.mean(i_list)))
        rows_sweep.append({
            "Cobertura_Vacinal_Pct": round(float(v) * 100, 1),
            "Taxa_Ataque_Residual_Media_Pct": round(att_m[-1], 2),
            "Taxa_Ataque_Residual_DP_Pct": round(att_s[-1], 2),
            "Dimensao_Kolmogorov_DK_Media": round(dk_m[-1], 3),
            "Dimensao_Kolmogorov_DK_DP": round(dk_s[-1], 3),
            "Dimensao_Informacao_DI_Media": round(di_m[-1], 3),
        })

    pd.DataFrame(rows_sweep).to_csv(os.path.join(results_dir, "tabela_varredura_vacinal.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.2), constrained_layout=True)

    ax = axes[0]
    for fit_o, col, mk, lbl in [
        (fit_c1, "#DC2626", "o", f"C1 Base (v=0%): D_K = {fit_c1['slope']:.3f} (R²={fit_c1['r2']:.4f})"),
        (fit_c2, "#D97706", "s", f"C2 Subótima (v=70%): D_K = {fit_c2['slope']:.3f} (R²={fit_c2['r2']:.4f})"),
        (fit_c3, "#7C3AED", "^", f"C3 Bolsões (v=80%): D_K = {fit_c3['slope']:.3f} (R²={fit_c3['r2']:.4f})"),
    ]:
        ax.scatter(fit_o["log_inv_b"], fit_o["log_n_b"], color=col, s=36, marker=mk, zorder=3)
        ax.plot(fit_o["log_inv_b"], fit_o["slope"] * fit_o["log_inv_b"] + fit_o["intercept"],
                color=col, lw=1.8, label=lbl)
    ax.set_title("(a) Regressão Log-Log de Kolmogorov D_K (Schiff, Sec. 1.5.1)")
    ax.set_xlabel("log₂(1 / b)  [Escala Inversa da Caixa]")
    ax.set_ylabel("log₂ N(b)  [Caixas Ocupadas pelo Surto]")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.6)

    ax = axes[1]
    ax2 = ax.twinx()

    l1, = ax.plot(v_sweep * 100, att_m, color="#DC2626", marker="o", ms=4.2, lw=2.0,
                  label="Taxa de Ataque nos Suscetíveis [%]")
    ax.fill_between(v_sweep * 100, np.maximum(0, np.array(att_m) - np.array(att_s)),
                    np.minimum(100, np.array(att_m) + np.array(att_s)), color="#DC2626", alpha=0.14)

    l2, = ax2.plot(v_sweep * 100, dk_m, color="#2563EB", marker="s", ms=4.2, lw=2.0, ls="--",
                   label="Dimensão de Kolmogorov D_K (Schiff)")
    ax2.fill_between(v_sweep * 100, np.maximum(0, np.array(dk_m) - np.array(dk_s)),
                     np.minimum(2.0, np.array(dk_m) + np.array(dk_s)), color="#2563EB", alpha=0.12)

    l3, = ax2.plot(v_sweep * 100, di_m, color="#059669", lw=1.8, ls=":",
                   label="Dimensão de Informação D_I (Schiff)")
    l4 = ax.axvline(PC_HERD * 100, color="#111827", ls="-.", lw=1.4,
                    label=f"Limiar Homogêneo EDO (1 - 1/R₀ = {PC_HERD*100:.1f}%)")

    ax.set_title("(b) Percolação de Imunidade Coletiva e Colapso Fractal")
    ax.set_xlabel("Cobertura Vacinal Tríplice Viral v [%]")
    ax.set_ylabel("Taxa de Ataque Residual [%]", color="#DC2626")
    ax2.set_ylabel("Dimensão Fractal (D_K e D_I)", color="#2563EB")
    ax.set_ylim(-5, 118)
    ax2.set_ylim(0.0, 2.35)
    ax.grid(True, alpha=0.25)

    lines = [l1, l2, l3, l4]
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=7.1, framealpha=0.92)

    fig.suptitle("Diagnóstico Fractal da Contenção do Sarampo via Dimensão de Similaridade (Schiff, Cap. 1)",
                 fontsize=11.0, fontweight="bold")
    fig.savefig(os.path.join(results_dir, "fig3_sarampo_fractal_imunidade.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Execução concluída com sucesso! Artefatos salvos em:", results_dir)


if __name__ == "__main__":
    main()
