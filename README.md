[README.md](https://github.com/user-attachments/files/36353911/README.md)
# Modelagem Espaço-Temporal da Propagação do Sarampo via Autômatos Celulares (SEIRV), Bolsões de Hesitação Vacinal e Diagnóstico Fractal de Imunidade Coletiva

**Autor:** Miguel Nunes  
**Afiliação:** Departamento de Estatística e Informática (DEINFO) — Universidade Federal Rural de Pernambuco (UFRPE) 
**Entrega Integrada:** *Fundamentos de Autômatos Celulares* e *Epidemiologia*

---

## Visão Geral
Este repositório contém o pacote computacional completo e o artigo científico (com todas as figuras embutidas no texto) dedicados à modelagem espaço-temporal do **Sarampo** (*Morbillivirus*) por meio de um **Autômato Celular (AC) estocástico bidimensional** estruturado no arcabouço compartimental **SEIRV** (*Suscetível, Exposto, Infectado, Recuperado e Vacinado Imune*).

O projeto integra:
1. **Modelos Compartimentais Epidemiológicos e Limiar de Imunidade Coletiva** (*Keeling & Rohani, 2008, Caps. 1 e 2*), comparando a integração contínua determinística via **Runge-Kutta de 4ª Ordem (RK4)** com a dinâmica discreta local em grade $80 \times 80$ ($N = 6.400$ indivíduos);
2. **Dimensão de Similaridade, Contagem de Caixas de Kolmogorov ($D_K$) e Dimensão de Informação ($D_I$)** (*Schiff, 2008, Cap. 1, Secs. 1.5 e 1.6*), utilizadas como assinaturas geométricas para diagnosticar a transição de fase de percolação vacinal e o impacto de bolsões espaciais de hesitação vacinal.

---

## Estrutura do Pacote

```text
ca-sarampo-seirv-ufrpe/
├── article/
│   └── artigo_miguel.pdf  # 
├── src/
│   ├── __init__.py                               # Inicialização do pacote Python
│   ├── measles_seirv_model.py                    # Motor vetorizado AC 2D (Moore/Von Neumann) + EDO SEIRV (RK4)
│   ├── fractal_similarity.py                     # Cálculo de Dimensão de Kolmogorov (D_K) e Informação (D_I)
│   └── run_measles_experiments.py                # Pipeline Monte Carlo (n=25), varredura vacinal e figuras
├── results/
│   ├── fig1_sarampo_dinamica_espacial.png        # Mapas espaciais 2D (t=25d e t=85d) nos cenários C1, C2, C3 e C6
│   ├── fig2_sarampo_curvas_seirv.png             # Curvas temporais SEIRV (EDO RK4 vs AC) e prevalência I(t)
│   ├── fig3_sarampo_fractal_imunidade.png        # Regressão log-log D_K e transição de percolação vacinal
│   ├── tabela_cenarios_monte_carlo.csv           # Resultados agregados (média ± d.p.) dos 6 cenários (n=25)
│   └── tabela_varredura_vacinal.csv              # Varredura paramétrica da cobertura vacinal (0% a 95%)
├── requirements.txt                              # Dependências Python necessárias
└── README.md                                     # Este guia de execução e documentação
```

---

## Requisitos e Como Executar

### 1. Pré-requisitos
* **Python 3.10+**
* Bibliotecas científicas listadas em `requirements.txt`: `numpy`, `scipy`, `matplotlib` e `pandas`.

### 2. Instalação das Dependências
No terminal, dentro da pasta `ca-sarampo-seirv-ufrpe/`, instale os pacotes necessários (recomenda-se o uso de um ambiente virtual `venv`):

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 3. Execução das Simulações e Geração dos Artefatos
Para executar todas as réplicas Monte Carlo ($n = 25$ por cenário), a varredura de imunidade coletiva e regerar as tabelas CSV e as figuras em alta resolução (`300 DPI`) na pasta `results/`:

```bash
python src/run_measles_experiments.py
```

### 4. Uso Programático dos Módulos
Também é possível importar diretamente o simulador e o módulo fractal em scripts próprios:

```python
from src.measles_seirv_model import run_measles_ca, solve_seirv_ode_rk4, compute_spatial_r0
from src.fractal_similarity import compute_fractal_dimensions

# Calcula R0 espacial para vizinhança de Moore (k=8)
r0_ac = compute_spatial_r0(p_inf=0.34, gamma=1.0 / 7.0, k_neighbors=8)

# Executa simulação estocástica 2D (cenário com bolsões de hesitação vacinal a 80%)
historico, snapshots, mancha_epidemica = run_measles_ca(
    L=80, T=140, v_cov=0.80, cluster_pockets=True, seed=42, record_snaps=[25, 85]
)

# Calcula Dimensão de Kolmogorov (D_K) e Dimensão de Informação (D_I)
dk, di, ajuste = compute_fractal_dimensions(mancha_epidemica)
print(f"R0_AC = {r0_ac:.2f} | D_K = {dk:.3f} (R² = {ajuste['r2']:.4f}) | D_I = {di:.3f}")
```

---

## Síntese dos Resultados Principais

| Cenário | Cobertura ($v$) | Distribuição | Pico $I$ (%) | Dia do Pico | Ataque Susc. (%) | Dimensão $D_K$ | Dimensão $D_I$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C1: Base Sem Vacina** | 0% | — | $4,08 \pm 0,28$ | 135,5 d | $45,8 \pm 2,5$ | $1,704 \pm 0,018$ | $1,836$ |
| **C2: Cobertura Subótima** | 70% | Homogênea | $0,10 \pm 0,03$ | 15,0 d | $1,5 \pm 0,8$ | $0,805 \pm 0,185$ | $0,854$ |
| **C3: Bolsões de Hesitação** | 80% | Agrupada | $1,35 \pm 0,11$ | 59,7 d | $47,0 \pm 1,5$ | $1,406 \pm 0,041$ | $1,698$ |
| **C4: Limiar Homogêneo** | 85% | Homogênea | $0,08 \pm 0,01$ | 2,1 d | $1,0 \pm 0,5$ | $0,384 \pm 0,142$ | $0,404$ |
| **C5: Bloqueio Seletivo + Vac** | 85% | Reativa | $0,08 \pm 0,01$ | 2,1 d | $1,0 \pm 0,5$ | $0,384 \pm 0,142$ | $0,404$ |
| **C6: Meta OMS Tríplice Viral** | 95% | Homogênea | $0,08 \pm 0,01$ | 0,3 d | $1,4 \pm 0,3$ | $0,145 \pm 0,078$ | $0,169$ |
