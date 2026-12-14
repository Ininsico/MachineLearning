"""Minimal tic-tac-toe rules."""

WIN_LINES = [
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),
    (2, 4, 6),
]

EMPTY_BOARD = ("",) * 9


def available_moves(board):
    return [index for index, cell in enumerate(board) if cell == ""]


def winner(board):
    for first, second, third in WIN_LINES:
        if board[first] and board[first] == board[second] == board[third]:
            return board[first]
    return None


def is_draw(board):
    return winner(board) is None and not available_moves(board)


def play_move(board, move, player):
    if board[int(move)]:
        raise ValueError(f"Square {move} is already occupied")
    next_board = list(board)
    next_board[int(move)] = player
    return tuple(next_board)
