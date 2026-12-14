"""Play one tic-tac-toe game with the trained agent.

Run from the project directory:

    python -m src.play
"""

import argparse

import joblib
import numpy as np

from .agent import TicTacToeAgent
from .config import RESULTS_DIR
from .env import EMPTY_BOARD, available_moves, is_draw, play_move, winner


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Play tic-tac-toe vs the agent.")
    parser.add_argument(
        "--model",
        default=str(RESULTS_DIR / "models" / "q_table.joblib"),
        help="Path to the trained Q-table bundle.",
    )
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args(argv)


def render(board):
    cells = [cell if cell else str(index + 1) for index, cell in enumerate(board)]
    lines = [
        " " + " | ".join(cells[0:3]),
        "---+---+---",
        " " + " | ".join(cells[3:6]),
        "---+---+---",
        " " + " | ".join(cells[6:9]),
    ]
    print("\n".join(lines))


def run(args) -> str:
    bundle = joblib.load(args.model)
    agent = TicTacToeAgent()
    agent.q_table = bundle["q_table"]
    rng = np.random.default_rng(args.seed)

    board = EMPTY_BOARD
    print("Agent is X, random opponent is O.\n")
    while True:
        action = agent.greedy_action(board, available_moves(board))
        board = play_move(board, action, "X")
        render(board)
        if winner(board) == "X":
            print("\nAgent wins.")
            return "win"
        if is_draw(board):
            print("\nDraw.")
            return "draw"
        opponent = int(rng.choice(available_moves(board)))
        board = play_move(board, opponent, "O")
        render(board)
        if winner(board) == "O":
            print("\nOpponent wins.")
            return "loss"
        if is_draw(board):
            print("\nDraw.")
            return "draw"


def main(argv=None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
