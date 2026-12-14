# Multi-Armed Bandit Comparison

Compare three exploration strategies on a 10-armed Bernoulli bandit:
**epsilon-greedy**, **UCB1**, and **Thompson sampling**. The project averages
50 independent runs of 1,000 pulls and reports cumulative reward, cumulative
regret, and how often each agent picks the optimal arm.

## Environment

Ten Bernoulli arms with fixed success probabilities:

`[0.25, 0.55, 0.45, 0.70, 0.35, 0.60, 0.50, 0.40, 0.65, 0.30]`

The optimal arm is index **3** with `p = 0.70`. Regret is measured against that
arm, so any pull of a suboptimal arm accumulates `0.70 - p(arm)`.

## Algorithms

| Agent | Rule |
|---|---|
| `epsilon_greedy` | Explore uniformly with probability 0.1, otherwise exploit the empirical mean. |
| `ucb1` | Try every arm once, then maximise `mean + 2 * sqrt(ln(t) / n)`; deterministic exploration bonus. |
| `thompson` | Beta(1,1) prior per arm, sample each posterior and pull the argmax; update `alpha`/`beta` with the reward. |

## Results

50 runs x 1,000 steps:

| Agent | Mean cumulative reward | Mean cumulative regret | Optimal-action rate |
|---|---:|---:|---:|
| **Thompson sampling** | **640.1** | **58.2** | **56.6%** |
| Epsilon-greedy (0.1) | 628.1 | 70.5 | 50.1% |
| UCB1 (c = 2) | 546.6 | 152.3 | 21.1% |

Thompson sampling wins, epsilon-greedy is close, and UCB1 explores heavily at
this horizon: with `c = 2` and only 1,000 pulls, the confidence bonus keeps
revisiting mediocre arms. That is an honest consequence of the standard
parameter choice, not a bug; reducing `c` shifts UCB1 towards exploitation.

## Project structure

```
MultiArmedBandit/
├── src/
│   ├── config.py
│   ├── env.py                 # Bernoulli bandit
│   ├── agents.py              # epsilon-greedy, UCB1, Thompson
│   └── train.py               # repeated experiments + plots
├── tests/test_pipeline.py
├── pytest.ini
├── requirements.txt
└── results/                   # generated, gitignored
```

## Quickstart

```bash
cd MultiArmedBandit
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m src.train
python -m pytest
```

## Usage

```bash
python -m src.train --steps 2000 --runs 100 --seed 7
```

Each run uses a fresh bandit seed and a fresh agent seed so curves are averaged
over independent stochastic environments.

## Methodology

1. Build the fixed Bernoulli environment and identify the optimal arm.
2. For each agent and each run, pull 1,000 times and update online.
3. Record cumulative reward and cumulative regret after every pull.
4. Average curves over runs and report final reward, regret, and optimal-action
   rate.
5. Plot average cumulative reward and regret side by side.

## Outputs

- `results/metrics.json` — arm probabilities, experiment settings, per-agent
  summary.
- `results/figures/bandit_curves.png` — reward and regret curves.

## Testing

```bash
python -m pytest
```

Five tests cover arm probabilities, epsilon-greedy incremental means, UCB1
untried-arm exploration, Thompson posterior updates, and a 25-step experiment
smoke run.

## Limitations

The environment is stationary and the horizon is short. Real recommenders face
non-stationary rewards, delayed feedback, and context; extensions such as
discounted UCB or contextual bandits are out of scope.
