# Blackjack Monte Carlo Control

Learn a Blackjack policy with **every-visit Monte Carlo control**. The agent
plays 100,000 epsilon-soft hands on the standard gymnasium environment, averages
returns per state-action pair, and is then evaluated greedily over 20,000
hands.

## Environment

Gymnasium `Blackjack-v1` with a usable ace and no natural blackjack:

- observation: `(player sum, dealer showing card, usable ace)`,
- actions: `0 = stick`, `1 = hit`,
- reward: `+1` win, `0` draw, `-1` loss.

The deck is effectively infinite, as implemented by gymnasium.

## Algorithm

Every-visit Monte Carlo control with an epsilon-soft behaviour policy:

- epsilon `0.1` during training,
- a trajectory of `(state, action)` pairs is recorded until the hand ends,
- each visited pair's Q value moves toward the terminal reward with a running
  mean: `Q(s,a) += (G - Q(s,a)) / N(s,a)`,
- greedy evaluation uses `argmax_a Q(s,a)` with no exploration.

The table covers **280 distinct states**.

## Results

Greedy evaluation over 20,000 hands:

| Win | Draw | Loss | Mean reward |
|---:|---:|---:|---:|
| 43.4% | 8.4% | 48.2% | **-0.048** |

Training-window mean reward improved from **-0.161** in the first 5,000 hands
to roughly **-0.05** by the end, as shown in
`results/figures/learning_curve.png`. The learned "value of sticking" heatmap
for hands without a usable ace is in `results/figures/stick_values.png`.

This is a basic Monte Carlo policy, not perfect basic strategy: optimal play
still loses about 0.5% per hand to the house, while this agent loses about
4.8%. It is clearly stronger than random play, and the remaining gap reflects
the limited tabular state and epsilon-soft training.

## Project structure

```
BlackjackMonteCarlo/
├── src/
│   ├── config.py
│   ├── env.py                 # gymnasium Blackjack-v1 helper
│   ├── agent.py               # every-visit MC control
│   ├── train.py               # training, evaluation, plots
│   └── play.py                # play one greedy hand
├── tests/test_pipeline.py
├── pytest.ini
├── requirements.txt
└── results/                   # generated, gitignored
```

## Quickstart

```bash
cd BlackjackMonteCarlo
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m src.train
python -m pytest
python -m src.play
```

## Usage

```bash
python -m src.train --episodes 300000 --eval-episodes 50000 --epsilon 0.05
python -m src.play
```

`play` prints the starting hand, every hit/stick decision, and the final reward.

## Methodology

1. Reset a hand and collect the agent's `(state, action)` trajectory using the
   epsilon-soft policy.
2. When the hand ends, update every visited pair toward the terminal reward.
3. Repeat for 100,000 hands and record mean reward per 5,000-hand window.
4. Evaluate greedily over 20,000 hands and save win/draw/loss rates.
5. Persist the Q-table, learning curve, and stick-value heatmap.

## Outputs

- `results/metrics.json` — training windows, states learned, evaluation.
- `results/models/q_table.joblib` — Q-table + training settings.
- `results/figures/learning_curve.png`, `stick_values.png`.

## Testing

```bash
python -m pytest
```

Five tests cover observation shape, legal action selection, running-mean
updates, evaluation rate consistency, and a short training loop.

## Limitations

The agent uses a coarse state (no card counting, no deck composition) and a
fixed epsilon schedule. It does not reach basic-strategy optimality, and
Monte Carlo updates have high variance compared with temporal-difference
methods. Extending to afterstates or expected SARSA would tighten the results.
