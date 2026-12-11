"""Run the experiments of the report.  Usage: ``python run_experiments.py <name>``.

Names: search, ordering, width, scale, memory, tactics, games, heuristics, limit, all
"""

import random
import sys
import time
import tracemalloc

from common import random_position, summary, save
from connect6.board import Board, PRESETS
from connect6.game import Game, RandomPlayer, SearchPlayer, play_game
from connect6.search import Searcher

NPOS = 10                       # positions per configuration (>= 10 runs)
POS_TURNS = 6                   # random turns played before the test position


def positions(n, count=NPOS):
    """Return ``count`` reproducible positions on an ``n x n`` board."""
    return [random_position(n, POS_TURNS, seed) for seed in range(count)]


def exp_search():
    """Minimax vs alpha-beta: nodes, time, value agreement (3 sizes x 4 depths)."""
    out = []
    for n in (11, 15, 19):
        poss = positions(n)
        for d in (1, 2, 3, 4):
            for alg in ("minimax", "alphabeta"):
                rows = []
                for i, g in enumerate(poss):
                    s = Searcher(alg, d, 8)
                    r = s.best_turn(g.board, g.to_move)
                    rows.append({"pos": i, "nodes": s.stats.nodes, "seconds": s.stats.seconds,
                                 "cutoffs": s.stats.cutoffs, "value": r.value, "turn": list(r.turn)})
                out.append({"n": n, "depth": d, "alg": alg, "rows": rows})
                print(n, d, alg, summary(x["nodes"] for x in rows)["mean"],
                      round(summary(x["seconds"] for x in rows)["mean"], 3), flush=True)
    save("search", out)


def exp_ordering():
    """Alpha-beta with and without best-first move ordering (n=15)."""
    out = []
    poss = positions(15)
    for d in (2, 3, 4):
        for ordering in (True, False):
            rows = []
            for g in poss:
                s = Searcher("alphabeta", d, 8, ordering=ordering)
                r = s.best_turn(g.board, g.to_move)
                rows.append({"nodes": s.stats.nodes, "seconds": s.stats.seconds, "value": r.value})
            out.append({"depth": d, "ordering": ordering, "rows": rows})
            print(d, ordering, summary(x["nodes"] for x in rows)["mean"], flush=True)
    save("ordering", out)


def exp_width():
    """Effect of the width K on cost and on agreement with the K=12 reference move."""
    poss = positions(15)
    ref = []
    for g in poss:
        ref.append(Searcher("alphabeta", 3, 12).best_turn(g.board, g.to_move).turn)
    out = []
    for k in (4, 6, 8, 10, 12):
        rows = []
        for g, rt in zip(poss, ref):
            s = Searcher("alphabeta", 3, k)
            r = s.best_turn(g.board, g.to_move)
            rows.append({"nodes": s.stats.nodes, "seconds": s.stats.seconds,
                         "agree": int(set(r.turn) == set(rt))})
        out.append({"k": k, "rows": rows})
        print(k, summary(x["nodes"] for x in rows)["mean"], flush=True)
    save("width", out)


def exp_scale():
    """Time per move and set-up time against board size (alpha-beta, depth 3, K=8)."""
    import connect6.board as cb
    out = []
    for n in (9, 11, 13, 15, 17, 19, 21, 25):
        cb._WINDOW_CACHE.pop(n, None)
        cb._NEIGH_CACHE.pop((n, 2), None)
        t0 = time.perf_counter()
        Board(n)
        setup = time.perf_counter() - t0
        poss = positions(n)
        rows = []
        for g in poss:
            s = Searcher("alphabeta", 3, 8)
            s.best_turn(g.board, g.to_move)
            rows.append({"nodes": s.stats.nodes, "seconds": s.stats.seconds})
        out.append({"n": n, "setup": setup, "windows": len(Board(n).windows), "rows": rows})
        print(n, round(setup, 4), summary(x["seconds"] for x in rows)["mean"], flush=True)
    save("scale", out)


def exp_memory():
    """Peak Python heap allocated during one search (tracemalloc), by depth and size."""
    out = []
    for n in (11, 15, 19):
        poss = positions(n, 5)
        for alg, depths in (("alphabeta", (1, 2, 3, 4)), ("minimax", (1, 2, 3))):
            for d in depths:
                peaks = []
                for g in poss:
                    tracemalloc.start()
                    Searcher(alg, d, 8).best_turn(g.board, g.to_move)
                    peaks.append(tracemalloc.get_traced_memory()[1] / 1024.0)
                    tracemalloc.stop()
                out.append({"n": n, "alg": alg, "depth": d, "kib": peaks})
                print(n, alg, d, round(summary(peaks)["mean"], 1), flush=True)
    # static footprint of one board (windows + counters)
    import connect6.board as cb
    foot = []
    for n in (11, 15, 19, 25):
        cb._WINDOW_CACHE.pop(n, None)
        cb._NEIGH_CACHE.pop((n, 2), None)
        tracemalloc.start()
        Board(n)
        foot.append({"n": n, "kib": tracemalloc.get_traced_memory()[0] / 1024.0})
        tracemalloc.stop()
    save("memory", {"search": out, "footprint": foot})


def plant_line(g, owner, length, rng):
    """Plant ``length`` stones of ``owner`` in an empty horizontal line with free ends."""
    n = g.n
    b = g.board
    for _ in range(500):
        r = rng.randrange(n)
        c = rng.randrange(0, n - 5)
        cells = [r * n + c + i for i in range(6)]
        if all(b.cells[x] == 0 for x in cells):
            for x in cells[:length]:
                b.place(x, owner)
            return True
    return False


def blockable(b, me):
    """True if some pair of stones of ``me`` removes every winning window of the opponent."""
    from itertools import combinations
    cells = list(b.cand)
    for x, y in combinations(cells, 2):
        b.place(x, me)
        b.place(y, me)
        ok = not b.hot[3 - me]
        b.remove(y, me)
        b.remove(x, me)
        if ok:
            return True
    return False


def exp_tactics():
    """Success rate on 'win in one turn' and 'forced block' positions (n=15)."""
    players = {"random": lambda: RandomPlayer(0),
               "greedy(d1)": lambda: SearchPlayer("alphabeta", 1, 8),
               "alphabeta d2": lambda: SearchPlayer("alphabeta", 2, 8),
               "alphabeta d3": lambda: SearchPlayer("alphabeta", 3, 8)}
    out = {}
    for kind in ("win", "block"):
        for name, mk in players.items():
            ok = 0
            total = 0
            for seed in range(30):
                rng = random.Random(seed)
                g = random_position(15, 3, 100 + seed)
                if kind == "win":
                    me, length = g.to_move, rng.choice((4, 5))
                    plant = plant_line(g, me, length, rng)
                else:
                    me = g.to_move
                    plant = plant_line(g, 3 - me, rng.choice((4, 5)), rng)
                if not plant or any(not [c for c in g.board.windows[w] if g.board.cells[c] == 0]
                                    for q in (1, 2) for w in g.board.hot[q]):
                    continue                      # planting accidentally completed six
                if kind == "block" and (g.board.hot[me] or not blockable(g.board, me)):
                    continue                      # skip already-lost (unblockable) positions
                total += 1
                b = g.board
                turn = mk().choose_turn(b, me, 2)
                won = False
                for c in turn:
                    won = b.place(c, me) or won
                good = won if kind == "win" else not b.hot[3 - me]
                ok += int(good)
            out["%s|%s" % (kind, name)] = {"ok": ok, "total": total}
            print(kind, name, ok, total, flush=True)
    save("tactics", out)


def openings(n, count, seed0=500):
    """Random 2-turn openings (a list of cell lists) for game experiments."""
    outs = []
    for i in range(count):
        g = random_position(n, 2, seed0 + i)
        outs.append([c for _, c in g.history])
    return outs


def match(mk_a, mk_b, n=15, games=20, values_a=None, values_b=None, max_turns=120):
    """Play ``games`` games: games/2 random openings, each played with both colour assignments."""
    res = {"a_wins": 0, "b_wins": 0, "draws": 0, "turns": [], "a_sec": 0.0, "b_sec": 0.0,
           "a_nodes": 0, "b_nodes": 0}
    ops = openings(n, games // 2)
    for i in range(games):
        op = ops[i // 2]
        a, b = mk_a(), mk_b()
        a_black = i % 2 == 0
        black, white = (a, b) if a_black else (b, a)
        w, turns, g = play_game(black, white, n=n, opening=op, max_turns=max_turns)
        if w == 0:
            res["draws"] += 1
        elif (w == 1) == a_black:
            res["a_wins"] += 1
        else:
            res["b_wins"] += 1
        res["turns"].append(turns)
        for pl, key in ((a, "a"), (b, "b")):
            res[key + "_sec"] += getattr(pl, "total_seconds", 0.0)
            res[key + "_nodes"] += getattr(pl, "total_nodes", 0)
    return res


def exp_games():
    """Playing-strength matches on a 15x15 board."""
    specs = [
        ("AB d2 vs Random", lambda: SearchPlayer("alphabeta", 2, 8), lambda: RandomPlayer(7)),
        ("AB d2 vs Greedy d1", lambda: SearchPlayer("alphabeta", 2, 8), lambda: SearchPlayer("alphabeta", 1, 8)),
        ("AB d3 vs AB d2", lambda: SearchPlayer("alphabeta", 3, 8), lambda: SearchPlayer("alphabeta", 2, 8)),
        ("AB d4 vs AB d3", lambda: SearchPlayer("alphabeta", 4, 8), lambda: SearchPlayer("alphabeta", 3, 8)),
        ("AB d2 vs Minimax d2", lambda: SearchPlayer("alphabeta", 2, 8), lambda: SearchPlayer("minimax", 2, 8)),
    ]
    out = {}
    for name, a, b in specs:
        t0 = time.time()
        out[name] = match(a, b)
        print(name, out[name]["a_wins"], out[name]["b_wins"], out[name]["draws"],
              round(time.time() - t0), flush=True)
    save("games", out)


def exp_heuristics():
    """Round robin of the three window-value presets (alpha-beta d2, 15x15)."""
    names = list(PRESETS)
    out = {}
    for i in range(3):
        for j in range(i + 1, 3):
            a, b = names[i], names[j]
            res = {"a_wins": 0, "b_wins": 0, "draws": 0}
            ops = openings(15, 10, seed0=900)
            for k in range(20):
                op = ops[k // 2]
                pa = SearchPlayer("alphabeta", 2, 8)
                pb = SearchPlayer("alphabeta", 2, 8)
                a_black = k % 2 == 0
                # each side evaluates with its own preset: use per-player value tables
                w = play_with_presets(op, pa, pb, PRESETS[a], PRESETS[b], a_black)
                key = "draws" if w == 0 else ("a_wins" if w == "a" else "b_wins")
                res[key] += 1
            out["%s vs %s" % (a, b)] = res
            print(a, b, res, flush=True)
    save("heuristics", out)


def play_with_presets(opening, pa, pb, va, vb, a_black, n=15, max_turns=120):
    """Play one game where each side searches on its own copy of the board/preset.

    Both boards receive every stone; side A's board uses preset ``va`` and side B's
    uses ``vb``.  Returns ``'a'``, ``'b'`` or 0.
    """
    ga, gb = Game(n, va), Game(n, vb)
    for g in (ga, gb):
        for c in opening:
            g.play(c)
    turns = 0
    while not ga.over and turns < max_turns:
        a_turn = (ga.to_move == 1) == a_black
        g_me, g_other = (ga, gb) if a_turn else (gb, ga)
        pl = pa if a_turn else pb
        stones = g_me.stones_left
        turn = pl.choose_turn(g_me.board, g_me.to_move, stones)
        for c in turn[:stones]:
            g_me.play(c)
            g_other.play(c)
            if g_me.over:
                break
        turns += 1
    if ga.winner == 0:
        return 0
    return "a" if (ga.winner == 1) == a_black else "b"


def exp_limit():
    """Where minimax stops being practical: depth 5, K=8, one position, with timeout."""
    g = random_position(15, POS_TURNS, 0)
    out = {}
    for alg, d, tl in (("alphabeta", 5, None), ("alphabeta", 6, None), ("minimax", 4, None)):
        s = Searcher(alg, d, 8)
        t0 = time.perf_counter()
        s.best_turn(g.board, g.to_move)
        out["%s d%d" % (alg, d)] = {"nodes": s.stats.nodes, "seconds": time.perf_counter() - t0}
        print(alg, d, out["%s d%d" % (alg, d)], flush=True)
    save("limit", out)


def exp_identical():
    """Sanity check: minimax and alpha-beta play move-for-move identical games."""
    out = []
    for i, op in enumerate(openings(15, 6, seed0=1300)):
        hist = {}
        for alg in ("minimax", "alphabeta"):
            w, turns, g = play_game(SearchPlayer(alg, 2, 8), SearchPlayer(alg, 2, 8),
                                    n=15, opening=op, max_turns=60)
            hist[alg] = [c for _, c in g.history]
        out.append({"opening": i, "identical": hist["minimax"] == hist["alphabeta"],
                    "stones": len(hist["alphabeta"])})
        print(out[-1], flush=True)
    save("identical", out)


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "all"
    funcs = {"search": exp_search, "ordering": exp_ordering, "width": exp_width,
             "scale": exp_scale, "memory": exp_memory, "tactics": exp_tactics,
             "games": exp_games, "heuristics": exp_heuristics, "limit": exp_limit,
             "identical": exp_identical}
    for key, fn in funcs.items():
        if name in (key, "all"):
            fn()
