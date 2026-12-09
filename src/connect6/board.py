"""Board model for Connect-6 with incremental window-based heuristic evaluation.

Design (see report, Section 3.3)
--------------------------------
* The board is a flat list of ``n*n`` cells (0 = empty, 1 = black, 2 = white).
* Every run of six consecutive cells (horizontal, vertical, two diagonals) is a
  *window*.  For each window we keep the number of black and white stones in it.
* A window containing stones of one colour only is "alive" for that colour and
  contributes ``VALUES[k]`` to that colour's score, where ``k`` is the stone count.
* Placing or removing a stone only touches the (at most 24) windows through that
  cell, so the heuristic score is maintained incrementally in O(1) per stone.
* ``hot[p]`` is the set of windows holding >= 4 stones of ``p`` and none of the
  opponent: if it is non-empty, ``p`` can win with the two stones of its turn.
* A candidate-cell set (empty cells within ``radius`` of any stone) keeps the
  branching factor independent of the board area.
"""

from itertools import product

WIN = 100000            # score used for forced wins / losses
EMPTY, BLACK, WHITE = 0, 1, 2

# Window value tables indexed by number of own stones (0..6) in a window that
# contains no opponent stone.  The presets are compared in the experiments.
PRESETS = {
    "balanced":   [0, 1, 6, 40, 300, 3000, WIN],
    "linear":     [0, 1, 2, 3, 4, 5, WIN],
    "aggressive": [0, 1, 5, 50, 1000, 10000, WIN],
}

_WINDOW_CACHE = {}      # n -> (windows, cell_windows, cell_window_sets)
_NEIGH_CACHE = {}       # (n, radius) -> list of neighbour lists


def build_windows(n):
    """Return all length-6 windows of an ``n x n`` board.

    Returns ``(windows, cell_windows, cell_window_sets)`` where ``windows`` is a list
    of 6-tuples of cell indices and ``cell_windows[c]`` lists the windows through
    cell ``c``.  Results are cached per board size.
    """
    if n in _WINDOW_CACHE:
        return _WINDOW_CACHE[n]
    windows = []
    for r, c in product(range(n), range(n)):
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            er, ec = r + 5 * dr, c + 5 * dc
            if 0 <= er < n and 0 <= ec < n:
                windows.append(tuple((r + i * dr) * n + (c + i * dc) for i in range(6)))
    cell_windows = [[] for _ in range(n * n)]
    for wid, w in enumerate(windows):
        for cell in w:
            cell_windows[cell].append(wid)
    cell_sets = [set(x) for x in cell_windows]
    _WINDOW_CACHE[n] = (windows, cell_windows, cell_sets)
    return _WINDOW_CACHE[n]


def build_neighbours(n, radius):
    """Return, for every cell, the list of cells within Chebyshev distance ``radius``."""
    key = (n, radius)
    if key not in _NEIGH_CACHE:
        out = []
        for r, c in product(range(n), range(n)):
            lst = []
            for dr, dc in product(range(-radius, radius + 1), repeat=2):
                rr, cc = r + dr, c + dc
                if (dr or dc) and 0 <= rr < n and 0 <= cc < n:
                    lst.append(rr * n + cc)
            out.append(lst)
        _NEIGH_CACHE[key] = out
    return _NEIGH_CACHE[key]


class Board:
    """Mutable Connect-6 board with O(1) incremental evaluation and undo support."""

    def __init__(self, n=19, values=None, radius=2):
        """Create an empty ``n x n`` board.

        :param n: board side length (must be >= 6).
        :param values: list of 7 window values (see ``PRESETS``); default "balanced".
        :param radius: candidate-window radius around existing stones.
        """
        if not isinstance(n, int) or n < 6:
            raise ValueError("Board size must be an integer >= 6")
        self.n = n
        self.values = list(values) if values else list(PRESETS["balanced"])
        if len(self.values) != 7:
            raise ValueError("values must contain 7 entries (0..6 stones)")
        self.radius = radius
        self.windows, self.cell_windows, self.cell_sets = build_windows(n)
        self.neigh = build_neighbours(n, radius)
        self.cells = [EMPTY] * (n * n)
        nw = len(self.windows)
        self.cnt = [None, [0] * nw, [0] * nw]     # cnt[p][w] = stones of p in window w
        self.score = [0, 0, 0]                    # score[p] = sum of alive-window values
        self.hot = [None, set(), set()]           # windows that allow p to win this turn
        self.near = [0] * (n * n)                 # number of stones within radius
        self.cand = set()                         # empty cells inside the candidate window
        self.stones = 0
        self.defence = 1.0                        # weight of opponent score in evaluation

    # ------------------------------------------------------------------ moves
    def place(self, cell, p):
        """Place a stone of colour ``p`` on ``cell``; return True if it completes six."""
        cells = self.cells
        if cells[cell] != EMPTY:
            raise ValueError("cell %d is not empty" % cell)
        cells[cell] = p
        o = 3 - p
        cp, co, sc, V = self.cnt[p], self.cnt[o], self.score, self.values
        hot_p, hot_o = self.hot[p], self.hot[o]
        won = False
        for w in self.cell_windows[cell]:
            kp = cp[w]
            ko = co[w]
            if ko == 0:
                sc[p] += V[kp + 1] - V[kp]
                if kp >= 3:
                    hot_p.add(w)
                if kp == 5:
                    won = True
            elif kp == 0:                      # window dies for the opponent
                sc[o] -= V[ko]
                if ko >= 4:
                    hot_o.discard(w)
            cp[w] = kp + 1
        near = self.near
        for nb in self.neigh[cell]:
            near[nb] += 1
            if near[nb] == 1 and cells[nb] == EMPTY:
                self.cand.add(nb)
        self.cand.discard(cell)
        self.stones += 1
        return won

    def remove(self, cell, p):
        """Undo ``place(cell, p)``.  Moves must be undone in reverse order."""
        cells = self.cells
        cells[cell] = EMPTY
        o = 3 - p
        cp, co, sc, V = self.cnt[p], self.cnt[o], self.score, self.values
        hot_p, hot_o = self.hot[p], self.hot[o]
        for w in self.cell_windows[cell]:
            kp = cp[w] - 1
            ko = co[w]
            cp[w] = kp
            if ko == 0:
                sc[p] -= V[kp + 1] - V[kp]
                if kp == 3:
                    hot_p.discard(w)
            elif kp == 0:
                sc[o] += V[ko]
                if ko >= 4:
                    hot_o.add(w)
        near, cand = self.near, self.cand
        for nb in self.neigh[cell]:
            near[nb] -= 1
            if near[nb] == 0:
                cand.discard(nb)
        if near[cell] > 0:
            cand.add(cell)
        self.stones -= 1

    # ------------------------------------------------------------- heuristics
    def attack(self, cell, q):
        """Heuristic gain for colour ``q`` of occupying ``cell`` (alive windows only)."""
        cq, co, V = self.cnt[q], self.cnt[3 - q], self.values
        total = 0
        for w in self.cell_windows[cell]:
            if co[w] == 0:
                k = cq[w]
                total += V[k + 1] - V[k]
        return total

    def evaluate(self, perspective, defence=1.0):
        """Static evaluation: own alive-window score minus ``defence`` * opponent's."""
        return self.score[perspective] - defence * self.score[3 - perspective]

    def candidates(self):
        """Return the empty cells in the candidate window (centre if the board is empty)."""
        if self.stones == 0:
            c = self.n // 2
            return [c * self.n + c]
        return list(self.cand)

    def is_full(self):
        """True when no empty cell remains."""
        return self.stones >= self.n * self.n

    def winning_cells(self, p):
        """Return the empty cells of one hot window of ``p`` (cells that win the game)."""
        for w in self.hot[p]:
            empties = [c for c in self.windows[w] if self.cells[c] == EMPTY]
            if empties:
                return empties
        return []

    def copy(self):
        """Return an independent copy built by replaying the stones (order-independent)."""
        b = Board(self.n, self.values, self.radius)
        for c, v in enumerate(self.cells):
            if v:
                b.place(c, v)
        return b

    def rc(self, cell):
        """Convert a flat index to ``(row, col)``."""
        return divmod(cell, self.n)

    def idx(self, r, c):
        """Convert ``(row, col)`` to a flat index."""
        return r * self.n + c
