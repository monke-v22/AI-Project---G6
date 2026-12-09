"""Game controller: turn rules, win/draw detection, move history and players."""

import random

from .board import Board, BLACK, WHITE
from .search import Searcher, generate_turns


class Game:
    """Connect-6 game state with the official turn rule.

    Black places a single stone on the first turn; afterwards each player places two
    stones per turn.  The first player to complete six or more stones in a row wins;
    the game is drawn when the board is full.
    """

    def __init__(self, n=19, values=None):
        """Start a new game on an ``n x n`` board."""
        self.board = Board(n, values)
        self.n = n
        self.to_move = BLACK
        self.stones_left = 1          # stones the current player still has to place
        self.winner = 0               # 0 = none, 1 = Black, 2 = White
        self.draw = False
        self.history = []             # list of (player, cell)

    @property
    def over(self):
        """True when the game has ended."""
        return bool(self.winner) or self.draw

    def stones_this_turn(self):
        """Number of stones the side to move places in the current turn (1 or 2)."""
        return 1 if not self.history else 2

    def play(self, cell):
        """Place one stone for the side to move; raises ``ValueError`` if illegal."""
        if self.over:
            raise ValueError("The game is already over")
        if not 0 <= cell < self.n * self.n:
            raise ValueError("Cell is outside the board")
        if self.board.cells[cell] != 0:
            raise ValueError("That cell is already occupied")
        p = self.to_move
        won = self.board.place(cell, p)
        self.history.append((p, cell))
        self.stones_left -= 1
        if won:
            self.winner = p
        elif self.board.is_full():
            self.draw = True
        elif self.stones_left == 0:
            self.to_move = 3 - p
            self.stones_left = 2
        return won

    def play_turn(self, turn):
        """Play every stone of ``turn`` (a tuple of cells)."""
        for c in turn:
            self.play(c)

    def undo(self, stones=1):
        """Take back the last ``stones`` stones and restore whose turn it is."""
        for _ in range(stones):
            if not self.history:
                break
            p, cell = self.history.pop()
            self.board.remove(cell, p)
        self.winner = 0
        self.draw = False
        self._recompute_turn()

    def _recompute_turn(self):
        """Derive ``to_move`` and ``stones_left`` from the number of stones played."""
        count = len(self.history)
        if count == 0:
            self.to_move, self.stones_left = BLACK, 1
            return
        m = count - 1                       # stones played after Black's first stone
        full, partial = divmod(m, 2)
        owner = WHITE if full % 2 == 0 else BLACK
        self.to_move = owner
        self.stones_left = 1 if partial else 2


class RandomPlayer:
    """Baseline: picks random cells inside the candidate window."""

    name = "random"

    def __init__(self, seed=None):
        """Create a random player with an optional seed."""
        self.rng = random.Random(seed)

    def choose_turn(self, board, player, stones):
        """Return a random turn of ``stones`` cells."""
        cands = board.candidates()
        k = min(stones, len(cands))
        return tuple(self.rng.sample(cands, k))


class SearchPlayer:
    """Player driven by a ``Searcher`` (depth 1 equals a greedy heuristic player)."""

    def __init__(self, algorithm="alphabeta", depth=2, width=8, defence=1.0,
                 ordering=True, time_limit=None, name=None):
        """Wrap a ``Searcher`` configured with the given parameters."""
        self.searcher = Searcher(algorithm, depth, width, defence, ordering, time_limit)
        self.name = name or "%s-d%d-k%d" % (algorithm, depth, width)
        self.last = None
        self.total_nodes = 0
        self.total_seconds = 0.0

    def choose_turn(self, board, player, stones):
        """Return the best turn found by the search."""
        res = self.searcher.best_turn(board, player, stones)
        self.last = res
        self.total_nodes += res.stats.nodes
        self.total_seconds += res.stats.seconds
        return res.turn


def play_game(black, white, n=15, values=None, opening=(), max_turns=200):
    """Play a full game between two players; ``opening`` is a list of forced cells.

    Returns ``(winner, turns, game)`` where winner is 0 for a draw/unfinished game.
    """
    g = Game(n, values)
    for c in opening:
        g.play(c)
    turns = 0
    while not g.over and turns < max_turns:
        player = black if g.to_move == BLACK else white
        stones = g.stones_left
        turn = player.choose_turn(g.board, g.to_move, stones)
        for c in turn[:stones]:
            g.play(c)
            if g.over:
                break
        turns += 1
    return g.winner, turns, g
