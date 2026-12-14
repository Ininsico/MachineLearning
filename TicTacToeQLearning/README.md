# Tic-Tac-Toe Q-Learning

Train a tabular Q-learning agent to play tic-tac-toe as **X** against a random
opponent. The agent learns from 20,000 self-play episodes and is evaluated over
1,000 greedy games.

## Environment

A minimal tic-tac-toe implementation: 9 squares, X moves first, win/draw
detection for rows, columns, and diagonals. Illegal moves are rejected and the
agent only ever selects from empty squares. The random opponent plays uniformly
from available squares.

## Algorithm

Tabular Q-learning with state = board tuple and action = square index:

- learning rate `0.2`, discount `0.9`,
- epsilon decays from `0.9` to `0.05` over 20,000 episodes,
- reward `+1` for an X win, `-1` for an O win, `0` for a draw or a non-terminal
  move,
- Q updates bootstrap from the agent's next decision state after the opponent
  replies.

The learned table covers **2,396 distinct legal states**.

## Results

Evaluation: 1,000 greedy games against the random opponent.

| Win | Draw | Loss | Score (win + 0.5 draw) |
|---:|---:|---:|---:|
| **99.0%** | 1.0% | **0.0%** | **99.5%** |

Training windows in `results/metrics.json` show the win rate climbing from
58.5% in the first 1,000 episodes to 99.0% by the end. The outcome curve is in
`results/figures/training_outcomes.png`.

## Project structure

```
TicTacToeQLearning/
├── src/
│   ├── config.py
│   ├── env.py                 # rules, win/draw detection
│   ├── agent.py               # Q-table with legal-action masking
│   ├── train.py               # self-play vs random, evaluation, plots
│   └── play.py                # render one greedy game
├── tests/test_pipeline.py
├── pytest.ini
├── requirements.txt
└── results/                   # generated, gitignored
```

## Quickstart

```bash
cd TicTacToeQLearning
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m src.train
python -m pytest
python -m src.play
```

## Usage

```bash
python -m src.train --episodes 50000 --eval-episodes 2000 --seed 7
python -m src.play --seed 3
```

`play` prints the board after every move and reports the result.

## Methodology

1. Start from an empty board and have X choose epsilon-greedily over legal
   squares.
2. After each X move, check for a win or draw; otherwise let the random
   opponent move and check again.
3. Apply Q-learning updates with terminal rewards, or bootstrap from the next
   X-turn state.
4. Decay epsilon and log outcomes in 1,000-episode windows.
5. Evaluate the greedy policy over 1,000 games and persist the Q-table.

## Outputs

- `results/metrics.json` — training windows, states learned, evaluation rates.
- `results/models/q_table.joblib` — Q-table + hyper-parameters.
- `results/figures/training_outcomes.png` — win/draw/loss rates over training.

## Testing

```bash
python -m pytest
```

Six tests cover row/column/diagonal wins, draws, occupied-square rejection,
legal action selection, Q updates, and a short training/evaluation run.

## Limitations

The opponent is random, so a near-perfect score is expected and does not imply
optimal play. Against perfect play, tic-tac-toe is a draw; a minimax or
self-play opponent would be needed to measure true policy quality. The Q-table
is also specific to X moving first.
