# Self-Play MARL

A GPU-vectorized 2v1 partially observable stochastic game (POSG) with two Traders and one Market Maker. All three agents interact on randomized $16 \times 16$ liquidity landscapes with dynamic resource depletion and regeneration, where each agent only observes a local $3 \times 3$ terrain patch and an exponentially decaying memory of its opponent's last sighted position. I use the environment to compare independent PPO (IPPO) against MAPPO under Centralized Training with Decentralized Execution (CTDE).

![Self-Play MARL architecture](architecture.png)

## Environment and observations

Each episode runs on a procedurally generated $16 \times 16$ reward landscape sampled from five mathematical surface families (Single Gaussian, Linear Plane, Sinusoidal Ridges, Bimodal Double Gaussian, and Rectified Sine-Cosine Grid), blended with uniform microstructure noise $\delta \in [0, 1]$ and min-max normalized into $[0, 1]$:

```math
Z_0(x, y) = \mathrm{Norm}\Big((1 - \delta) Z_{\text{base}}(x, y) + \delta \, \epsilon(x, y)\Big), \qquad \epsilon(x, y) \sim \mathrm{Uniform}(0, 1)
```

![Procedural reward landscapes](results/reward_landscapes.png)

To prevent static peak camping, the terrain is stateful. When Trader $i \in \{1, 2\}$ steps onto coordinate $p_i^t$, it harvests the current cell value $Z_t(p_i^t)$ minus a step cost of $0.05$, which depletes local liquidity by $\alpha_{\text{dep}} = 0.35$ while all cells regenerate exponentially toward $Z_0(x, y)$ at rate $\alpha_{\text{reg}} = 0.08$ per step:

```math
Z_{t+1}(x, y) = \mathrm{clamp}\Big( \big(1 - \alpha_{\text{dep}} \mathbb{I}(p_i^t = (x, y))\big) Z_t(x, y) + \alpha_{\text{reg}} \big(Z_0(x, y) - Z_t(x, y)\big), \; 0, \; 1 \Big)
```

An agent does not receive the full map. Opponents are only detected when they enter a $7 \times 7$ Chebyshev sight radius defined by $\Vert{}p_a^t - p_b^t\Vert{}_\infty \le 3$. Upon visual contact, the agent updates its last-seen target coordinate $\ell_i^t$ and resets its belief confidence scalar $\tau_i^t \in [0, 1]$ to $1.0$ ; when the opponent moves out of sight, confidence decays by $\beta = 0.85$ per step:

```math
\tau_i^t = \begin{cases} 1.0 & \text{if } \|p_i^t - p_{\text{target}}^t\|_\infty \le 3 \\ \beta \, \tau_i^{t-1} & \text{otherwise} \end{cases}
```

Each agent's 16-dimensional local observation combines its normalized position, realized 2D velocity $v_i^t$, flattened $3 \times 3$ local terrain patch, masked relative vector to its last-seen target, and belief confidence $\tau_i^t$:

```math
o_i^t = \left[ \frac{p_i^t}{15}, \; v_i^t, \; \mathrm{Patch}_{3 \times 3}(Z_t, p_i^t), \; \mathbb{I}(\tau_i^t > 0) \frac{\ell_i^t - p_i^t}{15}, \; \tau_i^t \right] \in \mathbb{R}^{16}
```

All three agents share the discrete five-action space:

```math
\mathcal{A} = \{\uparrow, \downarrow, \leftarrow, \rightarrow, \mathrm{stay}\}
```

A successful capture ($p_m^t = p_i^t$) gives the Market Maker $+10.0$ and the caught Trader $-10.0$ , terminating and auto-resetting that environment instance.

## Learning setup

Each agent has a decoupled actor network initialized with orthogonal weights (gain $\sqrt{2}$ on hidden `Tanh` layers and $0.01$ on the output layer so initial policy entropy starts at $\ln 5 \approx 1.6094$ ). Given its local observation $o_i^t$ , the actor outputs a categorical distribution over the five actions:

```math
\pi_{\theta_i}(a \mid o_i^t) = \mathrm{softmax}\big(f_{\theta_i}(o_i^t)\big)
```

The independent PPO baseline trains three separate actor-critic pairs where each critic only sees the local observation $o_i^t \in \mathbb{R}^{16}$. MAPPO keeps the actors decentralized but feeds a 57-dimensional global state comprising the concatenated joint observations plus exact pairwise relative vectors and Chebyshev distances for $(\text{T1}, \text{MM})$ , $(\text{T2}, \text{MM})$ , and $(\text{T1}, \text{T2})$ into a centralized critic $V_\phi$:

```math
s^t = \Big[ o_1^t, \; o_2^t, \; o_m^t, \; \Big\{ \frac{p_b^t - p_a^t}{15}, \; \frac{\|p_a^t - p_b^t\|_\infty}{15} \Big\}_{(a,b)} \Big] \in \mathbb{R}^{57}, \qquad V_\phi(s^t) \in \mathbb{R}^{3}
```

During execution and evaluation, each actor selects actions strictly from its own $16\text{D}$ local observation.

Both methods compute advantage targets via Generalized Advantage Estimation (GAE) with discount factor $\gamma = 0.95$ and $\lambda = 0.95$:

```math
\begin{aligned}
\delta_t^i &= r_t^i + \gamma (1 - d_t) V_i(s_{t+1}) - V_i(s_t) \\
\hat{A}_t^i &= \delta_t^i + \gamma \lambda (1 - d_t) \hat{A}_{t+1}^i
\end{aligned}
```

The policy update optimizes the clipped surrogate objective alongside a clipped value loss and Shannon entropy bonus:

```math
L_{\text{clip}}^i(\theta_i) = -\mathbb{E}_t \left[ \min \left( \rho_t^i \hat{A}_t^i, \; \mathrm{clip}(\rho_t^i, 1 - \epsilon, 1 + \epsilon) \hat{A}_t^i \right) \right], \qquad \rho_t^i = \frac{\pi_{\theta_i}(a_t^i \mid o_t^i)}{\pi_{\theta_{i,\text{old}}}(a_t^i \mid o_t^i)}
```

The implementation uses clipping threshold $\epsilon = 0.20$ , value-loss coefficient $0.50$ , entropy coefficient $0.01$ , global gradient norm clip $0.50$ , linear learning rate annealing from $3 \times 10^{-4}$ , and approximate KL divergence early stopping ($\hat{D}_{\text{KL}} = (\rho_t - 1) - \log \rho_t$).

## Results

The table below reports the converged mean step rewards and evaluation capture rates over a 400-update ($1,600$ PPO epoch / $13.1\text{M}$ transition) training run at baseline distortion $\delta = 0.15$:

| Metric / Agent | Independent PPO | MAPPO |
|:--|--:|--:|
| Trader 1 (Eval Reward) | 0.296 | 0.276 |
| Trader 2 (Eval Reward) | 0.342 | 0.356 |
| Market Maker (Eval Reward) | 0.063 | 0.105 |
| Market Maker Capture Rate | 60.5% | 79.3% |

MAPPO's centralized critic substantially strengthens the Market Maker's pursuit policy, lifting its evaluation step reward from $0.063$ to $0.105$ and increasing episode capture probability from $60.5\%$ to $79.3\%$ while Traders maintain high foraging returns ($0.24\text{--}0.36$).

![PPO and MAPPO reward comparison](results/ppo_vs_mappo.png)

The training curves and optimization diagnostics illustrate the three-phase co-evolutionary dynamics: an initial foraging boom (updates $0\text{--}25$ ), predator awakening as the Market Maker learns to exploit sighting vectors (updates $25\text{--}115$ ), and convergence to a stationary pursuit-evasion equilibrium (updates $115\text{--}400$ ).

| Independent PPO | MAPPO |
|:--:|:--:|
| ![Independent PPO training curves](results/ppo_training.png) | ![MAPPO training curves](results/mappo_training.png) |

![MAPPO optimization diagnostics](results/mappo_diagnostics.png)

### Spatial trajectories, 3D voxel arenas, and POMDP belief dynamics

The 2D/3D trajectory plots and 3D voxel renders show how Traders orbit high-liquidity regions while staying outside the Market Maker's capture cell, alongside the exact liquidity trench carved out during an episode.

| 2D Trajectories & $7 \times 7$ Radar Boxes | 3D Continuous Surface Trajectory |
|:--:|:--:|
| ![Agent trajectories](results/agent_trajectories.png) | ![3D terrain trajectory](results/terrain_trajectory.png) |

| 3D Voxel Arena & Agent Pillars | 3D Voxel Liquidity Depletion |
|:--:|:--:|
| ![3D voxel arena](results/voxel_arena.png) | ![3D voxel depletion](results/voxel_depletion.png) |

![2D liquidity depletion dynamics](results/depletion_dynamics.png)

![POMDP sighting memory decay and instantaneous rewards](results/belief_confidence_trace.png)

Across 200 evaluation episodes, the spatial visitation density heatmaps show how Traders distribute across reward peaks while the Market Maker patrols high-traffic corridors.

| Market Maker | Trader 1 | Trader 2 |
|:--:|:--:|:--:|
| ![Market Maker visitation density](results/market_maker_density.png) | ![Trader 1 visitation density](results/trader_1_density.png) | ![Trader 2 visitation density](results/trader_2_density.png) |

### Robustness to landscape distortion

Both methods were evaluated across increasing terrain distortion levels $\delta \in [0.0, 0.8]$ to test zero-shot robustness under landscape shift:

| Distortion $\delta$ | MAPPO T1 | MAPPO T2 | MAPPO MM | MAPPO Capture |
|---:|---:|---:|---:|---:|
| 0.0 | 0.270 | 0.334 | 0.096 | 74.8% |
| 0.1 | 0.276 | 0.356 | 0.105 | 79.3% |
| 0.2 | 0.291 | 0.359 | 0.098 | 78.5% |
| 0.4 | 0.304 | 0.352 | 0.105 | 82.2% |
| 0.6 | 0.328 | 0.373 | 0.097 | 80.5% |
| 0.8 | 0.378 | 0.411 | 0.087 | 78.3% |

![Distortion robustness sweep](results/distortion_robustness.png)

Full numerical tables and raw arrays are exported to `results/ppo_distortion.csv`, `results/mappo_distortion.csv`, `results/ppo_history.csv`, and `results/mappo_history.csv`.

## Repository layout

```text
.
├── README.md
├── architecture.png
├── requirements.txt
├── LICENSE
├── test_suite.py
├── train_long.py
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── environment.py
│   ├── agents.py
│   ├── training.py
│   ├── evaluation.py
│   └── visualization.py
├── checkpoints/
│   ├── ippo_agents.pt
│   └── mappo_agents_critic.pt
└── results/
    ├── agent_trajectories.png
    ├── belief_confidence_trace.png
    ├── depletion_dynamics.png
    ├── distortion_robustness.png
    ├── mappo_diagnostics.png
    ├── mappo_training.png
    ├── market_maker_density.png
    ├── ppo_training.png
    ├── ppo_vs_mappo.png
    ├── reward_landscapes.png
    ├── terrain_trajectory.png
    ├── trader_1_density.png
    ├── trader_2_density.png
    ├── voxel_arena.png
    ├── voxel_depletion.png
    ├── ppo_mappo_final.csv
    ├── ppo_history.csv
    ├── mappo_history.csv
    ├── ppo_distortion.csv
    ├── mappo_distortion.csv
    ├── observation_spec.csv
    ├── ppo_history.npy
    ├── mappo_history.npy
    ├── mappo_losses.npy
    ├── trader1_density.npy
    ├── trader2_density.npy
    └── market_maker_density.npy
```

## Run

Install the dependencies:

```bash
pip install -r requirements.txt
```

To run the full 400-update ($1,600$ PPO epoch) training pipeline, save model weights to `checkpoints/`, and generate all figures and CSV/NumPy artifacts in `results/`:

```python
from src.config import CFG, set_seed
from src.training import train_ppo, train_mappo
from src.visualization import run

set_seed(CFG.seed)
ppo_agents, ppo_history = train_ppo(n=400)
mappo_agents, critic, mappo_history, mappo_losses = train_mappo(n=400)

run(ppo_agents, ppo_history, mappo_agents, mappo_history, mappo_losses, o="results")
```

To run the automated unit and integration test suite:

```bash
python3 -m pytest test_suite.py -v
```