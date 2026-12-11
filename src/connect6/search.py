"""Minimax and Alpha-Beta search for Connect-6.

A *node* of the game tree is a whole **turn** (a pair of stones, or one stone for
Black's very first move) because Connect-6 players place two stones per turn.  The
branching factor is therefore controlled by a candidate window (cells near existing
stones) plus a width limit ``K``: the ``K`` best cells by the heuristic are kept and
all ``K*(K-1)/2`` pairs of them are the turns of that node.
"""

import time
from itertools import combinations

from .board import WIN

INF = float("inf")


class SearchTimeout(Exception):
    """Raised inside the search when the time limit expires."""


class SearchStats:
    """Counters collected during one search call."""

    def __init__(self):
        self.nodes = 0        # internal + leaf nodes visited
        self.leaves = 0       # leaf evaluations
        self.cutoffs = 0      # alpha-beta cut-offs
        self.gen_calls = 0    # calls of the turn generator
        self.seconds = 0.0
        self.depth_done = 0

    def as_dict(self):
        """Return the statistics as a plain dictionary (for CSV/JSON export)."""
        return dict(self.__dict__)


class SearchResult:
    """Result of ``Searcher.best_turn``: chosen turn, its value and statistics."""

    def __init__(self, turn, value, stats, root_moves):
        self.turn = turn              # tuple of cell indices
        self.value = value            # minimax value from the root player's view
        self.stats = stats
        self.root_moves = root_moves  # list of (turn, value) examined at the root


def generate_turns(board, p, width, ordering=True, stones=2):
    """Generate the candidate turns for player ``p``.

    1. If ``p`` already has a winning window, return only the winning turn.
    2. Score every candidate cell: own gain + ``defence`` * opponent gain
       (so blocking cells rank high).
    3. Keep the ``width`` best cells; build all pairs of them.
    4. If ``ordering`` is True, sort the pairs by the joint heuristic score
       (best first) which makes alpha-beta cut-offs much more likely.
    """
    cands = board.candidates()
    empties = []
    if board.hot[p]:
        if stones == 1:
            # One stone wins only in a window that already holds five; a window
            # with four needs two stones, so it must not cut the search short.
            for w in board.hot[p]:
                free = [c for c in board.windows[w] if board.cells[c] == 0]
                if len(free) == 1:
                    return [(free[0],)]
        else:
            empties = board.winning_cells(p)
    if empties:
        if len(empties) == 1:
            others = [c for c in cands if c != empties[0]]
            if others:
                return [(empties[0], max(others, key=lambda c: board.attack(c, p)))]
            return [(empties[0],)]
        return [(empties[0], empties[1])]
    d = board.defence
    scores = {}
    for c in cands:
        scores[c] = board.attack(c, p) + d * board.attack(c, 3 - p)
    top = sorted(cands, key=lambda c: (-scores[c], c))[:width]
    if stones == 1:
        return [(c,) for c in top]
    if len(top) < 2:
        return [(c,) for c in top]
    if not ordering:
        top.sort()
        return list(combinations(top, 2))
    V, cp, co, sets = board.values, board.cnt[p], board.cnt[3 - p], board.cell_sets
    keyed = []
    for a, b in combinations(top, 2):
        key = scores[a] + scores[b]
        for w in sets[a] & sets[b]:           # windows shared by both stones: synergy
            if co[w] == 0:
                k = cp[w]
                key += V[k + 2] - 2 * V[k + 1] + V[k]
        keyed.append((-key, a, b))
    keyed.sort()
    return [(a, b) for _, a, b in keyed]


class Searcher:
    """Depth-limited game-tree search (``minimax`` or ``alphabeta``) over turns."""

    def __init__(self, algorithm="alphabeta", depth=2, width=8, defence=1.0,
                 ordering=True, time_limit=None, progress_cb=None):
        """Configure the search.

        :param algorithm: ``"minimax"`` or ``"alphabeta"``.
        :param depth: number of turns (plies of pairs) searched, >= 1.
        :param width: number of best cells kept per node (turns = width*(width-1)/2).
        :param defence: weight of the opponent's score in the evaluation.
        :param ordering: sort turns best-first (affects only alpha-beta speed).
        :param time_limit: seconds; if set, iterative deepening is used.
        :param progress_cb: optional ``f(done, total, turn, value)`` called per root turn.
        """
        if algorithm not in ("minimax", "alphabeta"):
            raise ValueError("algorithm must be 'minimax' or 'alphabeta'")
        if depth < 1 or width < 2:
            raise ValueError("depth must be >= 1 and width >= 2")
        self.algorithm, self.depth, self.width = algorithm, depth, width
        self.defence, self.ordering = defence, ordering
        self.time_limit, self.progress_cb = time_limit, progress_cb
        self.stats = SearchStats()
        self._deadline = None
        self._root = 1

    # ------------------------------------------------------------ public API
    def best_turn(self, board, player, stones=2):
        """Return a ``SearchResult`` with the best turn for ``player`` on ``board``."""
        board.defence = self.defence
        self._root = player
        self.stats = SearchStats()
        t0 = time.perf_counter()
        if board.stones == 0:
            c = board.candidates()[0]
            self.stats.seconds = time.perf_counter() - t0
            return SearchResult((c,), 0, self.stats, [((c,), 0)])
        if self.time_limit:
            self._deadline = t0 + self.time_limit
            result = None
            for d in range(1, self.depth + 1):
                try:
                    result = self._root_search(board, player, stones, d)
                    self.stats.depth_done = d
                except SearchTimeout:
                    break
            if result is None:                # not even depth 1 finished: fall back
                self._deadline = None
                result = self._root_search(board, player, stones, 1)
                self.stats.depth_done = 1
        else:
            self._deadline = None
            result = self._root_search(board, player, stones, self.depth)
            self.stats.depth_done = self.depth
        self.stats.seconds = time.perf_counter() - t0
        result.stats = self.stats
        return result

    # --------------------------------------------------------------- helpers
    def _apply(self, board, turn, p):
        """Place the stones of ``turn``; return ``(won, stones_placed)``."""
        placed = 0
        won = False
        for c in turn:
            won = board.place(c, p)
            placed += 1
            if won:
                break
        return won, placed

    def _undo(self, board, turn, p, placed):
        """Remove the stones of ``turn`` in reverse order."""
        for i in range(placed - 1, -1, -1):
            board.remove(turn[i], p)

    def _leaf(self, board, to_move, ply):
        """Heuristic value of a leaf from the root player's view.

        If the side to move already owns a winning window it wins on the spot, which
        acts as a cheap one-turn quiescence check.
        """
        self.stats.leaves += 1
        if board.hot[to_move]:
            return (WIN - ply) if to_move == self._root else -(WIN - ply)
        return board.evaluate(self._root, self.defence)

    def _tick(self):
        """Count a node and check the clock every 256 nodes."""
        self.stats.nodes += 1
        if self._deadline is not None and (self.stats.nodes & 255) == 0:
            if time.perf_counter() > self._deadline:
                raise SearchTimeout()

    # ------------------------------------------------------------- root loop
    def _root_search(self, board, player, stones, depth):
        """Search the root with fixed ``depth``; returns a ``SearchResult``."""
        self.stats.nodes += 1
        turns = generate_turns(board, player, self.width, self.ordering, stones)
        self.stats.gen_calls += 1
        best_turn, best_val = turns[0], -INF
        alpha, beta = -INF, INF
        rows = []
        for i, turn in enumerate(turns):
            won, placed = self._apply(board, turn, player)
            try:
                if won:
                    val = WIN
                elif self.algorithm == "minimax":
                    val = self._minimax(board, 3 - player, depth - 1, 1)
                else:
                    val = self._alphabeta(board, 3 - player, depth - 1, 1, alpha, beta)
            finally:                          # also undo when SearchTimeout is raised
                self._undo(board, turn, player, placed)
            rows.append((turn, val))
            if val > best_val:
                best_val, best_turn = val, turn
                if self.algorithm == "alphabeta":
                    alpha = max(alpha, val)
            if self.progress_cb:
                self.progress_cb(i + 1, len(turns), turn, val)
        return SearchResult(best_turn, best_val, self.stats, rows)

    # --------------------------------------------------------------- minimax
    def _minimax(self, board, to_move, depth, ply):
        """Plain minimax: explores every generated turn (no pruning)."""
        self._tick()
        if depth == 0:
            return self._leaf(board, to_move, ply)
        turns = generate_turns(board, to_move, self.width, self.ordering)
        self.stats.gen_calls += 1
        if not turns:
            return 0
        maximizing = to_move == self._root
        best = -INF if maximizing else INF
        for turn in turns:
            won, placed = self._apply(board, turn, to_move)
            try:
                if won:
                    val = (WIN - ply) if maximizing else -(WIN - ply)
                else:
                    val = self._minimax(board, 3 - to_move, depth - 1, ply + 1)
            finally:                          # also undo when SearchTimeout is raised
                self._undo(board, turn, to_move, placed)
            if maximizing:
                if val > best:
                    best = val
            elif val < best:
                best = val
        return best

    # ------------------------------------------------------------ alpha-beta
    def _alphabeta(self, board, to_move, depth, ply, alpha, beta):
        """Minimax with alpha-beta pruning (fail-hard, same value as minimax)."""
        self._tick()
        if depth == 0:
            return self._leaf(board, to_move, ply)
        turns = generate_turns(board, to_move, self.width, self.ordering)
        self.stats.gen_calls += 1
        if not turns:
            return 0
        maximizing = to_move == self._root
        best = -INF if maximizing else INF
        for turn in turns:
            won, placed = self._apply(board, turn, to_move)
            try:
                if won:
                    val = (WIN - ply) if maximizing else -(WIN - ply)
                else:
                    val = self._alphabeta(board, 3 - to_move, depth - 1, ply + 1, alpha, beta)
            finally:                          # also undo when SearchTimeout is raised
                self._undo(board, turn, to_move, placed)
            if maximizing:
                if val > best:
                    best = val
                if best > alpha:
                    alpha = best
            else:
                if val < best:
                    best = val
                if best < beta:
                    beta = best
            if alpha >= beta:
                self.stats.cutoffs += 1
                break
        return best
