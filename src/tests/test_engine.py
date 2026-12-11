"""Unit tests for the Connect-6 engine (run: ``python -m unittest discover -s tests``)."""

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from connect6.board import Board, PRESETS, BLACK, WHITE  # noqa: E402
from connect6.game import Game, play_game, RandomPlayer  # noqa: E402
from connect6.search import Searcher  # noqa: E402


def brute_score(board, p):
    """Recompute the alive-window score of ``p`` from scratch (reference implementation)."""
    total = 0
    for w in board.windows:
        mine = sum(1 for c in w if board.cells[c] == p)
        theirs = sum(1 for c in w if board.cells[c] == 3 - p)
        if theirs == 0:
            total += board.values[mine]
    return total


def random_position(n, turns, seed):
    """Build a random non-finished position with ``turns`` random turns."""
    rng = random.Random(seed)
    g = Game(n)
    g.play(n * (n // 2) + n // 2)
    rp = RandomPlayer(seed)
    for _ in range(turns):
        if g.over:
            break
        g.play_turn(rp.choose_turn(g.board, g.to_move, 2))
    return g


class TestBoard(unittest.TestCase):
    def test_window_count_19(self):
        b = Board(19)
        # 2 * 19*14 (rows+cols) + 2 * 14*14 (two diagonal directions)
        self.assertEqual(len(b.windows), 2 * 19 * 14 + 2 * 14 * 14)

    def test_invalid_size(self):
        with self.assertRaises(ValueError):
            Board(5)

    def test_win_detection_all_directions(self):
        n = 12
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            b = Board(n)
            r0, c0 = 2, 6
            won = False
            for i in range(6):
                won = b.place((r0 + i * dr) * n + (c0 + i * dc), BLACK)
            self.assertTrue(won, "direction %s" % ((dr, dc),))

    def test_five_is_not_a_win(self):
        b = Board(12)
        won = [b.place(5 * 12 + c, BLACK) for c in range(5)]
        self.assertFalse(any(won))

    def test_incremental_score_matches_bruteforce(self):
        g = random_position(11, 12, seed=3)
        for p in (BLACK, WHITE):
            self.assertEqual(g.board.score[p], brute_score(g.board, p))

    def test_place_remove_restores_state(self):
        g = random_position(11, 8, seed=5)
        b = g.board
        snap = (list(b.score), list(b.cnt[1]), list(b.cnt[2]), set(b.cand),
                set(b.hot[1]), set(b.hot[2]), list(b.near))
        cells = random.Random(1).sample(sorted(b.cand), 4)
        placed = []
        for i, c in enumerate(cells):
            b.place(c, 1 + i % 2)
            placed.append((c, 1 + i % 2))
        for c, p in reversed(placed):
            b.remove(c, p)
        self.assertEqual(snap, (list(b.score), list(b.cnt[1]), list(b.cnt[2]), set(b.cand),
                                set(b.hot[1]), set(b.hot[2]), list(b.near)))


class TestGameRules(unittest.TestCase):
    def test_turn_structure(self):
        g = Game(9)
        self.assertEqual((g.to_move, g.stones_left), (BLACK, 1))
        g.play(0)
        self.assertEqual((g.to_move, g.stones_left), (WHITE, 2))
        g.play(1)
        self.assertEqual((g.to_move, g.stones_left), (WHITE, 1))
        g.play(2)
        self.assertEqual((g.to_move, g.stones_left), (BLACK, 2))

    def test_occupied_cell_rejected(self):
        g = Game(9)
        g.play(10)
        with self.assertRaises(ValueError):
            g.play(10)

    def test_undo_restores_turn(self):
        g = Game(9)
        for c in (40, 0, 1, 10, 11):
            g.play(c)
        before = (g.to_move, g.stones_left)
        g.play(20)
        g.undo(1)
        self.assertEqual((g.to_move, g.stones_left), before)

    def test_black_wins_with_six(self):
        g = Game(15)
        g.play(7 * 15 + 3)                       # black's single stone
        seq_w = [0, 2, 30, 32, 60, 62]   # scattered: White never gets close to six
        seq_b = [7 * 15 + c for c in range(4, 9)]
        # W W | B B | W W | B B | W W | B  (black needs 6 in row 7: cols 3..8)
        order = [seq_w[0], seq_w[1], seq_b[0], seq_b[1], seq_w[2], seq_w[3],
                 seq_b[2], seq_b[3], seq_w[4], seq_w[5], seq_b[4]]
        for c in order:
            g.play(c)
        self.assertEqual(g.winner, BLACK)
        with self.assertRaises(ValueError):
            g.play(100)

    def test_draw_on_full_board(self):
        n = 6
        rng = random.Random(0)
        while True:
            colours = [1] * 18 + [2] * 18
            rng.shuffle(colours)
            b = Board(n)
            ok = True
            for w in b.windows:
                if len({colours[c] for c in w}) == 1:
                    ok = False
                    break
            if ok:
                break
        blacks = [c for c in range(36) if colours[c] == 1]
        whites = [c for c in range(36) if colours[c] == 2]
        g = Game(n)
        bi = wi = 0
        while not g.over:
            if g.to_move == BLACK:
                g.play(blacks[bi])
                bi += 1
            else:
                g.play(whites[wi])
                wi += 1
        self.assertTrue(g.draw)
        self.assertEqual(g.winner, 0)


class TestSearch(unittest.TestCase):
    def _line_position(self, n, owner, length, blockers=()):
        b = Board(n)
        r = n // 2
        for i in range(length):
            b.place(r * n + 3 + i, owner)
        for c in blockers:
            b.place(c, 3 - owner)
        return b

    def test_takes_immediate_win(self):
        for alg in ("minimax", "alphabeta"):
            b = self._line_position(13, BLACK, 4)
            b.place(0, WHITE)
            b.place(1, WHITE)
            res = Searcher(alg, 2, 8).best_turn(b, BLACK)
            for c in res.turn:
                b.place(c, BLACK)
            self.assertTrue(any(b.cnt[BLACK][w] == 6 for w in range(len(b.windows))))

    def test_blocks_open_four(self):
        n = 13
        b = self._line_position(n, WHITE, 4)       # white has 4 in a row, black to move
        b.place(0, BLACK)
        b.place(1, BLACK)
        res = Searcher("alphabeta", 2, 8).best_turn(b, BLACK)
        for c in res.turn:
            b.place(c, BLACK)
        self.assertFalse(b.hot[WHITE], "black must neutralise every white winning window")

    def test_minimax_alphabeta_equivalence(self):
        for seed in range(6):
            g = random_position(13, 4 + seed, seed)
            if g.over:
                continue
            for depth in (1, 2, 3):
                m = Searcher("minimax", depth, 7).best_turn(g.board, g.to_move)
                a = Searcher("alphabeta", depth, 7).best_turn(g.board, g.to_move)
                self.assertEqual(m.value, a.value)
                self.assertEqual(m.turn, a.turn)
                self.assertLessEqual(a.stats.nodes, m.stats.nodes)

    def test_search_leaves_board_unchanged(self):
        g = random_position(13, 5, 9)
        before = (list(g.board.cells), list(g.board.score))
        Searcher("alphabeta", 3, 7).best_turn(g.board, g.to_move)
        self.assertEqual(before, (list(g.board.cells), list(g.board.score)))

    def test_single_stone_blocks_instead_of_extending_four(self):
        n = 13
        b = Board(n)
        for i in range(4):
            b.place(6 * n + 3 + i, BLACK)        # black four: not a win with one stone
        for c in range(5):
            b.place(c, WHITE)                    # white five: wins at cell 5 unless blocked
        res = Searcher("alphabeta", 2, 8).best_turn(b, BLACK, stones=1)
        self.assertEqual(res.turn, (5,))

    def test_timeout_leaves_board_unchanged(self):
        g = random_position(19, 6, 4)
        before = (list(g.board.cells), list(g.board.score), set(g.board.cand))
        res = Searcher("alphabeta", 6, 14, time_limit=1e-6).best_turn(g.board, g.to_move)
        self.assertEqual(before, (list(g.board.cells), list(g.board.score), set(g.board.cand)))
        self.assertTrue(all(g.board.cells[c] == 0 for c in res.turn))

    def test_first_move_is_centre(self):
        b = Board(9)
        res = Searcher("alphabeta", 2, 6).best_turn(b, BLACK, stones=1)
        self.assertEqual(res.turn, (4 * 9 + 4,))

    def test_search_player_beats_random(self):
        from connect6.game import SearchPlayer
        w, _, _ = play_game(SearchPlayer("alphabeta", 2, 6), RandomPlayer(1), n=11)
        self.assertEqual(w, BLACK)


if __name__ == "__main__":
    unittest.main()
