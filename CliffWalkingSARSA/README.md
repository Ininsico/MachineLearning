# CliffWalking: SARSA vs Q-Learning

Side-by-side comparison of **on-policy SARSA** and **off-policy Q-learning** on
the classic CliffWalking grid. Both agents share the same hyper-parameters and
training budget; their learned routes and training returns show the exploration
trade-off.

## Environment

Gymnasium `CliffWalking-v1`: a 4x12 grid with start `(3,0)`, goal `(3,11)`,
and a cliff along the bottom row between them. Every step costs `-1`;
stepping into the cliff costs `-100` and resets the agent to the start. Episodes
are capped at 200 steps.

## Algorithm

- Tabular Q-learning and SARSA with `alpha = 0.5`, `gamma = 1.0`,
  `epsilon = 0.1`.
- 500 training episodes per agent, followed by 100 greedy evaluation episodes.
- Runs and seeds are fixed for reproducibility.

## Results

| Agent | Training last-50 return | Greedy evaluation return | Steps | Success |
|---|---:|---:|---:|---:|
| Q-learning | -46.14 | **-13.00** | **13** | 100% |
| SARSA | **-25.58** | -17.00 | 17 | 100% |

The textbook difference appears exactly as expected:

- **Q-learning** learns the optimal 13-step path right along the cliff edge
  (row 2), because it bootstraps from the greedy next action regardless of
  exploration.
- **SARSA** learns the safer 17-step path along the top row, because its
  updates include the exploratory action actually taken, which makes the
  cliff-edge policy look dangerous during training.
- SARSA has the better *training* return (it falls off the cliff far less
  often), while Q-learning has the better *greedy* return.

## Project structure

```
CliffWalkingSARSA/
├── src/
│   ├── config.py
│   ├── env.py                 # gymnasium wrapper
│   ├── agents.py              # Q-learning and SARSA updates
│   ├── train.py               # compare, evaluate, plot
│   └── play.py                # run a greedy route
├── tests/test_pipeline.py
├── pytest.ini
├── requirements.txt
└── results/                   # generated, gitignored
```

## Quickstart

```bash
cd CliffWalkingSARSA
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m src.train
python -m pytest
python -m src.play --agent q_learning
```

## Usage

```bash
python -m src.train --episodes 1000 --eval-episodes 200 --seed 7
python -m src.play --agent sarsa
```

`play` accepts `q_learning` or `sarsa`, loads the saved Q-tables, and prints the
greedy coordinate route.

## Methodology

1. Wrap `CliffWalking-v1` with a 200-step time limit.
2. Train both agents on identical episodes with epsilon-greedy exploration.
3. Record episode returns and take 20-episode moving averages.
4. Evaluate the greedy policy for 100 episodes each and extract greedy paths.
5. Persist both Q-tables, metrics, learning curves, and route plots.

## Outputs

- `results/metrics.json` — hyper-parameters, training/evaluation summaries,
  greedy paths.
- `results/models/q_tables.joblib` — both Q-tables.
- `results/figures/learning_curves.png`, `greedy_paths.png`.

## Testing

```bash
python -m pytest
```

Seven tests cover the gymnasium reset/step API, cliff penalties, state
decoding, Q-learning and SARSA updates, legal actions, and a tiny training
loop.

## Limitations

CliffWalking is a tabular toy problem with deterministic transitions. The
result demonstrates the on-policy/off-policy distinction but does not address
function approximation, stochastic dynamics, or reward shaping.
