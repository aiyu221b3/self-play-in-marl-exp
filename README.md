# Self-Play MARL

A GPU-vectorized 2v1 partially observable stochastic game (POSG) with two Traders and one Market Maker. The three agents move on randomized $16 \times 16$ liquidity landscapes where resources deplete and regrow. Each agent sees only a small $3 \times 3$ patch of terrain and a fading memory of where it last saw its opponent. I use this environment to compare two ways of training the same agents: independent PPO (IPPO) and MAPPO, which adds a centralized critic through Centralized Training with Decentralized Execution (CTDE).

![Self-Play MARL architecture](architecture.png)

## The idea in brief

- **Traders** collect liquidity from the cells they stand on. They are rewarded for harvesting and punished for being caught.
- **The Market Maker** is rewarded for catching a Trader and gets nothing for harvesting.
- Every harvested cell is partly depleted and then slowly regrows, so staying on one peak does not pay.
- Nobody sees the whole map. Opponents are only noticed within a short range, after which the agent keeps a memory that fades.

### Key findings

- Both IPPO and MAPPO learn a strong pursuit and evasion game. The capture hazard rises about $7\times$ above a random policy.
- MAPPO's centralized critic gives a small but consistent edge in capture hazard (about $+2.5\%$ relative, higher in 18 of 20 paired seeds). Trader rewards are statistically indistinguishable.
- Evasion is real, not luck. Against a random Market Maker, trained Traders are caught $5.6\times$ less often than Traders that never move. Hiding what the Traders have seen of the Market Maker removes this effect completely.
- The Market Maker also depends on its sightings. Hiding them cuts its hazard about $20\times$.
- Policies trained at one terrain distortion keep working across a wide range of distortions without retraining.

### Reading guide

| Term | Meaning |
|:--|:--|
| POSG | Partially observable stochastic game: several agents act at once and each sees only part of the world. |
| PPO | Proximal Policy Optimization, a policy-gradient method that limits how far each update can move the policy. |
| IPPO | Every agent trains its own actor and its own critic using only its own observation. |
| MAPPO | Actors stay decentralized, but one critic reads the joint state during training. |
| CTDE | Centralized Training with Decentralized Execution: extra information is allowed in training, never at play time. |
| Actor | The network that picks actions. |
| Critic | The network that estimates how good a situation is, used to reduce the variance of learning. |
| GAE | Generalized Advantage Estimation, a way to score how much better an action was than expected. |
| Hazard | Captures per environment step: the probability that a given step ends in a capture. |

## Environment

### The landscape

Each episode runs on a procedurally generated $16 \times 16$ reward landscape drawn from five surface families:

1. Single Gaussian peak
2. Linear plane with a random direction
3. Sinusoidal ridges with random phases
4. Bimodal double Gaussian
5. Rectified sine-cosine grid with random phases

Every family is min-max normalized, blended with uniform noise, and normalized again into $[0, 1]$. The distortion $\delta \in [0, 1]$ sets the noise weight, and it is the same for all families:

```math
Z_0(x, y) = \mathrm{Norm}\Big((1 - \delta)\, Z_{\text{base}}(x, y) + \delta\, \epsilon(x, y)\Big), \qquad \epsilon(x, y) \sim \mathrm{Uniform}(0, 1)
```

$\delta = 0$ gives a smooth surface and $\delta = 1$ gives pure noise. Training uses $\delta = 0.15$. Maps come from a pre-generated bank of 16,384 landscapes, and one eighth of the bank is regenerated at every PPO update so the agents keep seeing new terrain.

### Depleting and regrowing terrain

Peak camping would be an easy strategy, so the terrain has state. Let $Z_t(x, y)$ be the current value of a cell and $n_t(x, y) \in \{0, 1, 2\}$ the number of Traders standing on it. In one step the Traders first harvest, then each Trader depletes its cell by $\alpha_{\text{dep}} = 0.35$ (two Traders on one cell deplete it twice), then every cell regrows toward its original value $Z_0$ at rate $\alpha_{\text{reg}} = 0.08$:

```math
Z'_t(x, y) = (1 - \alpha_{\text{dep}})^{\,n_t(x, y)}\, Z_t(x, y)
```

```math
Z_{t+1}(x, y) = Z'_t(x, y) + \alpha_{\text{reg}}\big(Z_0(x, y) - Z'_t(x, y)\big)
```

Both updates keep every value inside $[0, 1]$. A cell that one Trader stands on at every step settles at

```math
Z_\infty = \frac{\alpha_{\text{reg}}}{1 - (1 - \alpha_{\text{dep}})(1 - \alpha_{\text{reg}})}\, Z_0 \approx 0.199\, Z_0
```

so camping a single peak keeps only about a fifth of its value.

### What each agent sees

An opponent is only detected inside a $7 \times 7$ window around the agent, which is a Chebyshev distance of at most 3:

```math
\lVert p_a - p_b \rVert_\infty = \max\big(|\Delta \text{row}|,\ |\Delta \text{col}|\big) \le 3
```

Traders track the Market Maker. The Market Maker tracks the nearer Trader (ties go to Trader 1). When the target is in view, the agent stores its position as the last-seen coordinate $\ell_i^t$ and sets its confidence $\tau_i^t$ to 1. When the target is out of view, confidence fades by $\beta = 0.85$ per step:

```math
\tau_i^t = \begin{cases} 1 & \text{if the target is within distance 3} \\ \beta\, \tau_i^{t-1} & \text{otherwise} \end{cases}
```

Each agent's observation $o_i^t \in \mathbb{R}^{16}$ has five parts:

| Part | Size | Description |
|:--|--:|:--|
| Position $p_i^t / 15$ | 2 | Row and column, scaled to $[0, 1]$. |
| Velocity $v_i^t$ | 2 | The move that actually happened, which is zero if a wall blocked it. |
| Terrain patch | 9 | The $3 \times 3$ cell values around the agent. |
| Relative last-seen vector | 2 | $(\ell_i^t - p_i^t) / 15$, set to zero once confidence falls below $10^{-4}$. |
| Confidence $\tau_i^t$ | 1 | How fresh the memory is. |

```math
o_i^t = \Big[\ \tfrac{p_i^t}{15},\ \ v_i^t,\ \ \mathrm{Patch}_{3 \times 3}(Z_t, p_i^t),\ \ \mathbb{I}(\tau_i^t > 10^{-4})\,\tfrac{\ell_i^t - p_i^t}{15},\ \ \tau_i^t\ \Big]
```

Positions are always written as (row, column). Every agent has the same five actions:

```math
\mathcal{A} = \{\uparrow,\ \downarrow,\ \leftarrow,\ \rightarrow,\ \mathrm{stay}\}
```

### Rewards and capture

A capture happens when the Market Maker and a Trader end a step on the same cell or swap cells head-on. A capture ends the episode, and that environment instance resets automatically. There is no time limit, so an episode only ends through a capture.

On a normal step the rewards are:

```math
r_{\text{Trader } i}^t = Z_t(p_i^t) - 0.05, \qquad r_{\text{MM}}^t = -0.05
```

The Traders collect the cell value minus a step cost of $0.05$. The Market Maker pays the step cost and harvests nothing. On a capture step the rewards are overwritten:

```math
r_{\text{caught Trader}}^t = -10, \qquad r_{\text{MM}}^t = +10
```

Overwritten means the capture step has no harvest and no step cost. If both Traders are hit in the same step, the Market Maker still receives $+10$ once. Combining the two cases gives the Market Maker's expected step reward in terms of the hazard $h$:

```math
r_{\text{MM}} = -0.05\,(1 - h) + 10\,h = 10.05\,h - 0.05
```

## Learning setup

### Actors

Each agent has its own actor network: two hidden layers of 64 `Tanh` units, orthogonal initialization with gain $\sqrt{2}$ in the hidden layers and $0.01$ in the output layer. The small output gain makes the initial policy almost uniform, so the initial entropy is $\ln 5 \approx 1.6094$. From its own local observation, the actor outputs a probability for each action:

```math
\pi_{\theta_i}(a \mid o_i^t) = \mathrm{softmax}\big(f_{\theta_i}(o_i^t)\big)
```

### IPPO and MAPPO

The only difference between the two methods is what the critic sees.

| | Critic input | Critic output |
|:--|:--|:--|
| IPPO | The agent's own 16-dimensional observation $o_i^t$ | One value per agent (three separate critics) |
| MAPPO | A 57-dimensional global state $s^t$ | One value per agent (3 in total) |

The MAPPO state joins the three observations with exact pairwise offsets and distances for the pairs (T1, MM), (T2, MM) and (T1, T2):

```math
s^t = \Big[\ o_1^t,\ o_2^t,\ o_m^t,\ \Big\{\tfrac{p_b^t - p_a^t}{15},\ \tfrac{\lVert p_a^t - p_b^t \rVert_\infty}{15}\Big\}_{(a, b)}\ \Big] \in \mathbb{R}^{57}
```

That is $3 \times 16 = 48$ observation values plus $3 \times 3 = 9$ pairwise values. The centralized critic exists only during training. At execution and evaluation time every actor chooses actions from its own 16-dimensional observation alone.

### Advantage estimation

Both methods score actions with Generalized Advantage Estimation, using discount $\gamma = 0.95$ and trace parameter $\lambda = 0.95$. Here $d_t = 1$ when a capture ended the episode at step $t$:

```math
\delta_t^i = r_t^i + \gamma\,(1 - d_t)\,V_i(s_{t+1}) - V_i(s_t)
```

```math
\hat{A}_t^i = \delta_t^i + \gamma\lambda\,(1 - d_t)\,\hat{A}_{t+1}^i
```

The factor $(1 - d_t)$ stops value from leaking across an episode boundary. The value at the end of a rollout is bootstrapped from the observations after the final step. Advantages are then normalized per agent over the rollout.

### PPO objective

The policy update compares the new policy to the one that collected the data through the probability ratio $\rho_t^i$ and clips it so no single update moves the policy too far:

```math
\rho_t^i = \frac{\pi_{\theta_i}(a_t^i \mid o_t^i)}{\pi_{\theta_{i,\text{old}}}(a_t^i \mid o_t^i)}, \qquad L_{\text{clip}}^i = -\,\mathbb{E}_t\Big[\min\big(\rho_t^i \hat{A}_t^i,\ \mathrm{clip}(\rho_t^i,\, 1 - \epsilon,\, 1 + \epsilon)\,\hat{A}_t^i\big)\Big]
```

It is combined with a clipped value loss and an entropy bonus that keeps the policy exploring. Early stopping watches the approximate KL divergence $\hat{D}_{\text{KL}} = (\rho_t - 1) - \log \rho_t$, averaged over agents and checked after each epoch.

Actors and critics use separate Adam optimizers and separate gradient-clipping pools, so a critic gradient spike never rescales an actor update.

| Setting | Value |
|:--|:--|
| Discount $\gamma$, GAE $\lambda$ | 0.95, 0.95 |
| Clip threshold $\epsilon$ | 0.20 |
| Value coefficient, entropy coefficient | 0.50, 0.01 |
| Gradient norm clip (per agent) | 0.50 |
| Learning rate | $3 \times 10^{-4}$, annealed linearly to zero |
| Adam $\varepsilon$ | $10^{-5}$ |
| KL early stop | 0.02 |
| Rollout | 64 steps $\times$ 512 environments = 32,768 transitions |
| PPO epochs, minibatch size | 4, 8,192 |
| Hidden width | 64 |

A 400-update run uses $13.1\text{M}$ transitions and $6{,}400$ gradient steps.

### Speed

The three agents' networks are stored as stacked weight tensors and evaluated with batched matrix multiplies. Losses are summed over agents, gradients are clipped per agent, and Adam acts elementwise, so the stacked IPPO agents train exactly like three independent learners. The environment and trainer contain no per-environment Python loops. They reach about $115\text{k}$ transitions per second on an RTX 4050 laptop GPU, so one 400-update run takes about 100 seconds.

## Results

All numbers come from 20 paired seeds per algorithm. For a given seed, IPPO and MAPPO start from identical actor weights and the same map bank. Training metrics are averages over the last 20 updates with stochastic policies.

| Metric (mean over 20 seeds) | Random policy | IPPO | MAPPO |
|:--|--:|--:|--:|
| Trader 1 reward | n/a | 0.262 | 0.265 |
| Trader 2 reward | n/a | 0.304 | 0.308 |
| Market Maker reward | -0.007 | 0.246 | 0.254 |
| Capture hazard (per step) | 0.0043 | 0.0295 | 0.0302 |

Both methods learn a strong pursuit policy, with the hazard about $7\times$ above the random baseline. MAPPO's centralized critic gives a small but consistent edge. The paired per-seed difference in final hazard is $+0.00075$ (standard error $0.0001$, about $+2.5\%$ relative). MAPPO is higher in 18 of 20 seeds, with one tie and one seed lower, and the paired $t$ statistic is about $7.4$. Trader rewards differ by less than $0.005$, which is within noise. An earlier single-seed result that MAPPO lifts capture from $60.5\%$ to $79.3\%$ does not survive the rebuilt environment and multi-seed evaluation, so the claim here is only that the centralized critic helps the Market Maker slightly.

![Learning curves, mean and 95% confidence interval over seeds (10-update moving average)](results/learning_curves.png)

The curves show two regimes. Early on, the Traders earn the most (reward about $0.43$ near update 25) while the Market Maker is still close to random. As the Market Maker learns to exploit its sighting vector (updates about 25 to 100), Trader reward falls toward $0.26$ to $0.31$ and the hazard climbs to about $0.03$. After update 100 the hazard stays near that level and drifts down slightly while policy entropy keeps falling ($0.57 \to 0.33$). The KL reading of $0$ at the end of training is the learning rate annealing to zero, not convergence. The KL early-stopping threshold was never reached (KL stayed below $0.002$).

![Paired final hazard per seed](results/paired_capture.png)

### Held-out evaluation and cross-play

Evaluation uses separate map banks (seeds $10{,}000$ to $10{,}019$, one per training seed) that training never sees. Each cell is the mean over 20 seeds, with 4,096 environments per seed, one episode per environment and a 100-step horizon.

- **Hazard:** captures per environment step.
- **Capture:** the fraction of episodes with a capture inside the horizon.
- **Traders:** the mean step reward of the two Traders.
- **MM:** the mean step reward of the Market Maker.

Per-seed standard deviations are in `results/crossplay.csv`.

| Matchup (Traders vs Market Maker) | Hazard | Capture | Traders | MM |
|:--|--:|--:|--:|--:|
| random vs random | 0.0043 | 34.8% | 0.204 | -0.007 |
| IPPO vs IPPO | 0.0301 | 96.6% | 0.279 | 0.253 |
| MAPPO vs MAPPO | 0.0308 | 96.7% | 0.283 | 0.260 |
| IPPO greedy | 0.0287 | 94.6% | 0.281 | 0.238 |
| MAPPO greedy | 0.0292 | 94.6% | 0.286 | 0.243 |
| IPPO Traders vs random MM | 0.0005 | 5.1% | 0.367 | -0.045 |
| MAPPO Traders vs random MM | 0.0006 | 5.5% | 0.372 | -0.044 |
| random Traders vs IPPO MM | 0.0487 | 98.2% | -0.021 | 0.440 |
| random Traders vs MAPPO MM | 0.0496 | 98.4% | -0.026 | 0.448 |
| IPPO Traders vs MAPPO MM | 0.0306 | 96.8% | 0.277 | 0.257 |
| MAPPO Traders vs IPPO MM | 0.0307 | 96.5% | 0.283 | 0.258 |

Held-out hazard is about $2\%$ higher than in the training logs ($0.0301$ and $0.0308$ against $0.0295$ and $0.0302$), so there is no generalization gap on unseen maps. The cause of the small increase is not isolated. The held-out MAPPO minus IPPO difference of $+0.00066$ agrees with the training-based $+0.00075$.

The trained Market Maker catches random Traders in $98\%$ of episodes but catches trained Traders at a hazard about $40\%$ lower ($0.030$ against $0.049$), so the Traders do adapt. A random Market Maker catches trained Traders roughly $8\times$ less often than random Traders. Taking the most likely action (greedy) gives a slightly lower hazard than sampling from the policy. Cross-play between IPPO and MAPPO policies lands inside the self-play range, so the two algorithms converge to compatible behavior.

![Matchup hazards](results/crossplay.png)

### Spatial behavior

The visit-density maps show the fraction of alive steps each agent spends in each cell over 512 held-out episodes, for a random policy and for the seed-0 IPPO and MAPPO agents.

| Random | IPPO | MAPPO |
|:--:|:--:|:--:|
| ![Random visit density](results/density_random.png) | ![IPPO visit density](results/density_ippo.png) | ![MAPPO visit density](results/density_mappo.png) |

One held-out episode per algorithm, with trails, the depleting terrain and cumulative rewards:

| IPPO | MAPPO |
|:--:|:--:|
| ![IPPO episode trace](results/trace_ippo.png) | ![MAPPO episode trace](results/trace_mappo.png) |

The Market Maker's cumulative reward drifts down by the step cost and jumps by about $10$ on the capture step, as the reward definition predicts.

In the trained matchups the Traders concentrate on the border ring and especially the corners, spending $44\%$ to $50\%$ of their steps on the 60 border cells against $23\%$ for a uniform spread. The Market Maker patrols the central region and rarely visits the outer ring. Each density figure has its own colour scale and shows a single seed, so brightness is not comparable across figures.

### Ablation: what do the sightings contribute?

Two controls separate evasion from simple positioning. Stay-put Traders never move. Zeroed sightings set an agent's last-seen vector and confidence inputs to zero, so it cannot use what it has seen of its opponent.

| Traders | Market Maker | Hazard | Border share |
|:--|:--|--:|--:|
| random | random | 0.0043 | 0.236 |
| stay-put | random | 0.0028 | 0.238 |
| IPPO | random | 0.0005 | 0.503 |
| IPPO, sightings zeroed | random | 0.0049 | 0.192 |
| IPPO | IPPO | 0.0301 | 0.440 |
| IPPO | IPPO, sightings zeroed | 0.0014 | 0.692 |
| MAPPO | random | 0.0006 | 0.506 |
| MAPPO, sightings zeroed | random | 0.0048 | 0.204 |
| MAPPO | MAPPO | 0.0305 | 0.443 |
| MAPPO | MAPPO, sightings zeroed | 0.0015 | 0.693 |

Border share is the fraction of Trader steps on the outer ring of 60 cells (uniform share $0.234$). All values are means over 20 seeds.

Evasion is real. Against a random Market Maker, trained Traders are captured at $0.0005$ to $0.0006$ per step, $5.6\times$ less often than Traders that never move ($0.0028$). When the sighting inputs are zeroed, the hazard returns to the random level ($0.0048$ to $0.0049$) and the border preference falls to or below the uniform share, so both behaviours depend on tracking the opponent.

The Market Maker depends on its sightings as well. With them zeroed, the hazard against trained Traders drops about $20\times$ ($0.0301$ to $0.0014$), though it stays about $3\times$ above a random Market Maker ($0.0005$). Zeroed inputs are partly off-distribution, so this shows dependence, not exactly how much the policy uses the sightings. The border share of $0.69$ against a blind Market Maker, and the blind Traders' hazard sitting slightly above random, are measured but not explained.

![Ablation of sighting features](results/ablation.png)

### Robustness to landscape distortion

Policies trained at $\delta = 0.15$ are evaluated at other distortions with no retraining. Hazard is captures per environment step, and the Trader columns are mean reward per step. All values are means over 20 seeds on held-out maps.

| $\delta$ | IPPO hazard | MAPPO hazard | Random Traders | IPPO Traders | MAPPO Traders |
|--:|--:|--:|--:|--:|--:|
| 0.00 | 0.0310 | 0.0318 | 0.182 | 0.281 | 0.285 |
| 0.05 | 0.0306 | 0.0313 | 0.189 | 0.283 | 0.286 |
| 0.10 | 0.0305 | 0.0312 | 0.196 | 0.280 | 0.285 |
| 0.15 | 0.0301 | 0.0308 | 0.204 | 0.279 | 0.283 |
| 0.20 | 0.0299 | 0.0305 | 0.211 | 0.277 | 0.282 |
| 0.30 | 0.0295 | 0.0300 | 0.225 | 0.275 | 0.279 |
| 0.40 | 0.0292 | 0.0299 | 0.240 | 0.277 | 0.281 |
| 0.60 | 0.0294 | 0.0302 | 0.267 | 0.294 | 0.297 |
| 0.80 | 0.0302 | 0.0312 | 0.290 | 0.329 | 0.332 |

The capture hazard varies by only about $6\%$ across the whole range, and the capture rate stays between $96.4\%$ and $97.4\%$. Random Traders earn more as $\delta$ grows, because noise flattens the landscape and any cell becomes worth about as much as any other. The advantage of trained over random Traders therefore shrinks from about $0.10$ at $\delta = 0$ to about $0.03$ at $\delta = 0.6$. MAPPO has the higher hazard at every $\delta$, but the nine points come from the same 20 checkpoints, so they are one result, not nine.

![Distortion sweep](results/distortion.png)

### Limitations

- The MAPPO advantage is small. It is consistent across seeds but does not show up in Trader reward.
- The distortion sweep is zero-shot. It tests robustness of the $\delta = 0.15$ policies and does not say how agents trained at each $\delta$ would behave.
- Zeroing sighting features is partly off-distribution for the networks, so the ablation measures dependence, not exact information use.
- All results use one environment configuration and 400 updates per run.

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
│   ├── experiments.py
│   └── visualization.py
├── checkpoints/
│   └── {ippo,mappo}_u400_s{seed}.pt
└── results/
    ├── learning_curves.png
    ├── paired_capture.png
    ├── crossplay.{png,csv}
    ├── ablation.{png,csv}
    ├── distortion.{png,csv}
    ├── density_{random,ippo,mappo}.png
    ├── trace_{ippo,mappo}.png
    └── runs/
        └── {ippo,mappo}_u400_s{seed}.npz
```

| File | Purpose |
|:--|:--|
| `config.py` | All hyperparameters in one frozen `Config`. |
| `environment.py` | The GPU-vectorized game: maps, observations, rewards, captures, auto-reset. |
| `agents.py` | Stacked actors and the local and centralized critics. |
| `training.py` | Rollout collection, GAE and the PPO update for IPPO and MAPPO. |
| `evaluation.py` | Held-out simulation, cross-play, visit densities and episode traces. |
| `experiments.py` | The ablation and the distortion sweep. |
| `visualization.py` | Every figure and table, written as PNG and CSV. |
| `test_suite.py` | 69 automated tests. |

## Run

Install the dependencies:

```bash
pip install -r requirements.txt
```

Train IPPO and MAPPO for 400 updates over 20 seeds. Finished runs are skipped, so the command can be interrupted and resumed. Checkpoints go to `checkpoints/` and per-update histories to `results/runs/`:

```bash
python train_long.py --updates 400 --seeds 20
```

Generate the learning curves, the paired IPPO vs MAPPO statistic, the cross-play table, the visit densities and the episode traces:

```bash
python -m src.visualization --updates 400
```

Run the ablation and the distortion sweep on the trained checkpoints (takes a few minutes):

```bash
python -m src.experiments --updates 400
```

Train a single agent set programmatically:

```python
from src.training import Trainer

trainer = Trainer(algo="mappo")
history = trainer.train(400)
trainer.save("checkpoints/mappo.pt")
```

Run the 69-test unit and integration suite:

```bash
python -m pytest test_suite.py -v
```