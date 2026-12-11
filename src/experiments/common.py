"""Shared helpers for the experiments: reproducible positions and statistics."""

import os
import random
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from connect6.game import Game, RandomPlayer  # noqa: E402

RESULTS = os.path.join(os.path.dirname(__file__), "..", "..", "data", "results")
os.makedirs(RESULTS, exist_ok=True)


def random_position(n, turns, seed):
    """Reproducible mid-game position: centre stone + ``turns`` random turns (no winner)."""
    while True:
        rng = random.Random(seed)
        g = Game(n)
        g.play(n * (n // 2) + n // 2)
        rp = RandomPlayer(rng.random())
        for _ in range(turns):
            g.play_turn(rp.choose_turn(g.board, g.to_move, 2))
            if g.over:
                break
        if not g.over and not g.board.hot[1] and not g.board.hot[2]:
            return g
        seed += 1000


def summary(xs):
    """Return mean, median, std, best (min) and worst (max) of a list of numbers."""
    xs = list(xs)
    return {"mean": statistics.fmean(xs), "median": statistics.median(xs),
            "std": statistics.pstdev(xs) if len(xs) > 1 else 0.0,
            "min": min(xs), "max": max(xs), "n": len(xs)}


def save(name, obj):
    """Write ``obj`` as JSON into data/results/<name>.json."""
    import json
    with open(os.path.join(RESULTS, name + ".json"), "w") as f:
        json.dump(obj, f, indent=1)
