# Grid World Q-Learning

Tabular Q-learning on a deterministic 6x6 grid world. The agent learns to
reach the goal while avoiding four obstacles, and the project visualises both
the learning curve and the greedy policy as a grid of arrows.

## Environment

- 6x6 grid, start `(0,0)`, goal `(5,5)`, obstacles at `(1,1)`, `(2,3)`,
  `(3,1)`, `(4,4)`.
- Four actions: up, right, down, left. Invalid moves leave the agent in place.
- Reward `-0.01` per step, `+1` on reaching the goal, episode capped at 100
  steps. The optimal route takes 10 actions.

## Algorithm

Tabular Q-learning with an epsilon-greedy behaviour policy:

- learning rate `0.1`, discount `0.99`,
- epsilon decays linearly from `0.9` to `0.05` over 1,000 episodes,
- greedy evaluation over 100 episodes.

## Results

| Metric | Training (last 50) | Evaluation (greedy) |
|---|---:|---:|
| Mean return | 0.906 | **0.910** |
| Mean steps | 10.42 | **10.0** |
| Success rate | — | **100%** |

The greedy policy finds the 10-step optimal path on every evaluation episode.
The learned arrow field is in `results/figures/learned_policy.png`.

## Project structure

```
GridWorldQLearning/
├── src/
│   ├── config.py              # grid layout and defaults
│   ├── env.py                 # GridWorld dynamics
│   ├── agent.py               # Q-table agent
│   ├── train.py               # training, evaluation, plots
│   └── play.py                # run one greedy episode
├── tests/test_pipeline.py
├── pytest.ini
├── requirements.txt
└── results/                   # generated, gitignored
```

## Quickstart

```bash
cd GridWorldQLearning
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m src.train
python -m pytest
python -m src.play
```

## Usage

```bash
python -m src.train --episodes 2000 --eval-episodes 200 --seed 7
python -m src.play
```

`play` loads the saved Q-table and prints the full coordinate route plus
success status.

## Methodology

1. Reset to the start cell and choose actions epsilon-greedily.
2. Apply the Q-learning update
   `Q(s,a) += alpha * (r + gamma * max Q(s') - Q(s,a))`.
3. Decay epsilon each episode and record return and episode length.
4. Evaluate the greedy policy with epsilon = 0 and report success rate, return,
   and steps.
5. Persist the Q-table, metrics, learning curve, and policy arrows.

## Outputs

- `results/metrics.json` — environment layout, training summary, evaluation.
- `results/models/q_table.joblib` — Q-table + grid metadata.
- `results/figures/learning_curve.png`, `learned_policy.png`.

## Testing

```bash
python -m pytest
```

Six tests cover encoding/decoding, blocked moves, goal rewards and termination,
the Q-learning update, greedy action selection, and a short training run that
must solve a 3x3 grid.

## Limitations

The environment is deterministic and tiny, so tabular Q-learning converges
quickly. There is no stochastic transition model, no continuous state, and the
reward shaping is fixed; it is an educational baseline rather than a benchmark
for deep RL.
