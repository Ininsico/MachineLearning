import numpy as np

from src.agent import TicTacToeAgent
from src.env import (
    EMPTY_BOARD,
    available_moves,
    is_draw,
    play_move,
    winner,
)
from src.train import evaluate, train_episode


def test_winner_detection_rows_columns_diagonals():
    row_win = ("X", "X", "X", "", "", "", "", "", "")
    column_win = ("O", "", "", "O", "", "", "O", "", "")
    diagonal_win = ("X", "", "", "", "X", "", "", "", "X")
    assert winner(row_win) == "X"
    assert winner(column_win) == "O"
    assert winner(diagonal_win) == "X"
    assert winner(EMPTY_BOARD) is None


def test_draw_detection():
    board = ("X", "O", "X", "X", "O", "O", "O", "X", "X")
    assert winner(board) is None
    assert is_draw(board)


def test_moves_and_occupied_square():
    board = play_move(EMPTY_BOARD, 4, "X")
    assert board[4] == "X"
    assert 4 not in available_moves(board)
    try:
        play_move(board, 4, "O")
    except ValueError:
        pass
    else:
        raise AssertionError("occupied square should be rejected")


def test_agent_selects_legal_actions():
    agent = TicTacToeAgent(seed=0)
    board = play_move(play_move(EMPTY_BOARD, 0, "X"), 4, "O")
    legal = available_moves(board)
    for _ in range(50):
        assert agent.select_action(board, legal) in legal


def test_update_changes_q_values():
    agent = TicTacToeAgent(learning_rate=1.0)
    agent.update(EMPTY_BOARD, 4, 1.0, None, None, True)
    assert agent.q_values(EMPTY_BOARD)[4] == 1.0


def test_short_training_and_evaluation():
    agent = TicTacToeAgent(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(50):
        train_episode(agent, rng, epsilon=0.2)
    assert len(agent.q_table) > 0
    rates = evaluate(agent, episodes=20, seed=1)
    assert abs(sum(rates[key] for key in ("win_rate", "draw_rate", "loss_rate")) - 1.0) < 1e-9
