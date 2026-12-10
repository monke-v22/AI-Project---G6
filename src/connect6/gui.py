"""Tkinter GUI for the Connect-6 player.

Features: user-selected board size, Human-vs-Human / Human-vs-AI / AI-vs-AI play,
choice of Minimax or Alpha-Beta with adjustable depth, width and heuristic, live
visualisation of the AI search (progress bar, ranked root turns, candidate cells),
a side-by-side Minimax / Alpha-Beta comparison tab and export of games and results.
"""

import csv
import json
import queue
import threading
import time
import tkinter as tk
import tracemalloc
from tkinter import filedialog, messagebox, ttk

from .board import PRESETS, BLACK, WHITE
from .game import Game
from .search import Searcher

BOARD_BG = "#e8c27a"
COLS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def cell_name(n, cell):
    """Human-readable coordinate such as ``K10`` for a flat cell index."""
    r, c = divmod(cell, n)
    return "%s%d" % (COLS[c], n - r)


class App(tk.Tk):
    """Main application window."""

    def __init__(self):
        """Build all widgets and start a default 15x15 game."""
        super().__init__()
        self.title("Connect-6 - Minimax / Alpha-Beta player")
        self.geometry("1180x760")
        self.minsize(1000, 700)
        self.game = Game(15)
        self.cell = 36
        self.margin = 30
        self.hint = None              # turn drawn as a hint / AI preview
        self.preview = None
        self.stats_log = []           # one dict per AI move (exported as CSV)
        self.q = queue.Queue()
        self.thinking = False
        self._build_vars()
        self._build_ui()
        self.new_game()

    # --------------------------------------------------------------- widgets
    def _build_vars(self):
        """Create the Tk variables holding the settings."""
        self.v_size = tk.StringVar(value="15")
        self.v_mode = tk.StringVar(value="Human vs AI")
        self.v_human = tk.StringVar(value="Black")
        self.v_alg = tk.StringVar(value="Alpha-Beta")
        self.v_depth = tk.StringVar(value="3")
        self.v_width = tk.StringVar(value="8")
        self.v_heur = tk.StringVar(value="balanced")
        self.v_def = tk.StringVar(value="1.0")
        self.v_time = tk.StringVar(value="0")
        self.v_cands = tk.BooleanVar(value=False)
        self.v_status = tk.StringVar()
        self.v_info = tk.StringVar(value="No AI move yet.")
        self.v_cmp_depth = tk.StringVar(value="3")

    def _build_ui(self):
        """Create the board canvas and the control notebook."""
        left = ttk.Frame(self)
        left.pack(side="left", fill="both", expand=True, padx=6, pady=6)
        self.canvas = tk.Canvas(left, bg="#f4f4f4", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Button-1>", self.on_click)
        self.canvas.bind("<Configure>", lambda e: self.redraw())
        ttk.Label(left, textvariable=self.v_status, font=("Arial", 12, "bold")).pack(
            fill="x", pady=(4, 0))
        right = ttk.Frame(self, width=380)
        right.pack(side="right", fill="y", padx=6, pady=6)
        nb = ttk.Notebook(right)
        nb.pack(fill="both", expand=True)
        self.tab_play, self.tab_cmp = ttk.Frame(nb), ttk.Frame(nb)
        nb.add(self.tab_play, text="Play")
        nb.add(self.tab_cmp, text="Compare algorithms")
        self._build_play_tab()
        self._build_compare_tab()

    def _row(self, parent, label, widget_factory, r):
        """Helper: one labelled row in a grid."""
        ttk.Label(parent, text=label).grid(row=r, column=0, sticky="w", pady=2)
        w = widget_factory(parent)
        w.grid(row=r, column=1, sticky="ew", pady=2, padx=4)
        return w

    def _build_play_tab(self):
        """Controls: board size, mode, algorithm parameters, buttons, search view."""
        f = self.tab_play
        f.columnconfigure(1, weight=1)
        r = 0
        self._row(f, "Board size (6-25)", lambda p: ttk.Spinbox(
            p, from_=6, to=25, textvariable=self.v_size, width=6), r); r += 1
        self._row(f, "Mode", lambda p: ttk.Combobox(
            p, textvariable=self.v_mode, state="readonly",
            values=["Human vs AI", "Human vs Human", "AI vs AI"]), r); r += 1
        self._row(f, "Human plays", lambda p: ttk.Combobox(
            p, textvariable=self.v_human, state="readonly", values=["Black", "White"]), r); r += 1
        self._row(f, "Algorithm", lambda p: ttk.Combobox(
            p, textvariable=self.v_alg, state="readonly",
            values=["Alpha-Beta", "Minimax"]), r); r += 1
        self._row(f, "Depth (turns)", lambda p: ttk.Spinbox(
            p, from_=1, to=6, textvariable=self.v_depth, width=6), r); r += 1
        self._row(f, "Width K (cells/node)", lambda p: ttk.Spinbox(
            p, from_=3, to=14, textvariable=self.v_width, width=6), r); r += 1
        self._row(f, "Heuristic preset", lambda p: ttk.Combobox(
            p, textvariable=self.v_heur, state="readonly", values=list(PRESETS)), r); r += 1
        self._row(f, "Defence weight", lambda p: ttk.Entry(p, textvariable=self.v_def, width=8), r); r += 1
        self._row(f, "Time limit s (0 = off)", lambda p: ttk.Entry(p, textvariable=self.v_time, width=8), r); r += 1
        ttk.Checkbutton(f, text="Show candidate cells", variable=self.v_cands,
                        command=self.redraw).grid(row=r, column=0, columnspan=2, sticky="w"); r += 1
        bf = ttk.Frame(f)
        bf.grid(row=r, column=0, columnspan=2, sticky="ew", pady=4); r += 1
        for i, (t, cmd) in enumerate([("New game", self.new_game), ("Undo turn", self.undo_turn),
                                      ("Hint", self.request_hint), ("AI move", self.ai_move_now)]):
            ttk.Button(bf, text=t, command=cmd).grid(row=0, column=i, padx=2)
        ef = ttk.Frame(f)
        ef.grid(row=r, column=0, columnspan=2, sticky="ew"); r += 1
        for i, (t, cmd) in enumerate([("Save game", self.save_game), ("Moves CSV", self.export_moves),
                                      ("AI stats CSV", self.export_stats), ("Board PNG", self.export_png)]):
            ttk.Button(ef, text=t, command=cmd).grid(row=0, column=i, padx=2)
        ttk.Separator(f).grid(row=r, column=0, columnspan=2, sticky="ew", pady=6); r += 1
        ttk.Label(f, text="Search progress").grid(row=r, column=0, columnspan=2, sticky="w"); r += 1
        self.progress = ttk.Progressbar(f, mode="determinate")
        self.progress.grid(row=r, column=0, columnspan=2, sticky="ew"); r += 1
        ttk.Label(f, textvariable=self.v_info, wraplength=350, justify="left").grid(
            row=r, column=0, columnspan=2, sticky="w", pady=4); r += 1
        ttk.Label(f, text="Best root turns (click to preview)").grid(
            row=r, column=0, columnspan=2, sticky="w"); r += 1
        self.tree = ttk.Treeview(f, columns=("turn", "value"), show="headings", height=8)
        self.tree.heading("turn", text="Turn")
        self.tree.heading("value", text="Value (bound if pruned)")
        self.tree.column("turn", width=120)
        self.tree.column("value", width=120)
        self.tree.grid(row=r, column=0, columnspan=2, sticky="ew")
        self.tree.bind("<<TreeviewSelect>>", self.on_tree_select)

    def _build_compare_tab(self):
        """Side-by-side Minimax vs Alpha-Beta comparison on the current position."""
        f = self.tab_cmp
        top = ttk.Frame(f)
        top.pack(fill="x", pady=4)
        ttk.Label(top, text="Max depth").pack(side="left")
        ttk.Spinbox(top, from_=1, to=4, textvariable=self.v_cmp_depth, width=4).pack(side="left", padx=4)
        ttk.Button(top, text="Run comparison", command=self.run_compare).pack(side="left", padx=4)
        ttk.Button(top, text="Export CSV", command=self.export_compare).pack(side="left")
        ttk.Label(f, text="Uses the current position, width, heuristic and defence weight.\n"
                          "Minimax is limited to depth 4 (it explodes beyond).",
                  wraplength=350).pack(anchor="w")
        cols = ("depth", "alg", "value", "nodes", "cut", "sec", "kib")
        self.cmp_tree = ttk.Treeview(f, columns=cols, show="headings", height=10)
        for c, t, w in zip(cols, ("Depth", "Algorithm", "Value", "Nodes", "Cutoffs", "Time s", "Mem KiB"),
                           (45, 80, 60, 70, 55, 55, 60)):
            self.cmp_tree.heading(c, text=t)
            self.cmp_tree.column(c, width=w, anchor="center")
        self.cmp_tree.pack(fill="x", pady=4)
        self.cmp_canvas = tk.Canvas(f, height=230, bg="white", highlightthickness=1)
        self.cmp_canvas.pack(fill="x", pady=4)
        self.cmp_rows = []
        self.cmp_msg = tk.StringVar()
        ttk.Label(f, textvariable=self.cmp_msg, wraplength=350).pack(anchor="w")

    # ------------------------------------------------------------- settings
    def _int(self, var, name, lo, hi):
        """Parse an integer setting; show an error dialog and raise on failure."""
        try:
            v = int(var.get())
        except ValueError:
            messagebox.showerror("Invalid input", "%s must be a whole number." % name)
            raise
        if not lo <= v <= hi:
            messagebox.showerror("Invalid input", "%s must be between %d and %d." % (name, lo, hi))
            raise ValueError(name)
        return v

    def _float(self, var, name, lo, hi):
        """Parse a float setting with range validation."""
        try:
            v = float(var.get())
        except ValueError:
            messagebox.showerror("Invalid input", "%s must be a number." % name)
            raise
        if not lo <= v <= hi:
            messagebox.showerror("Invalid input", "%s must be between %g and %g." % (name, lo, hi))
            raise ValueError(name)
        return v

    def make_searcher(self, algorithm=None, depth=None, progress=None):
        """Create a ``Searcher`` from the current settings (validated)."""
        alg = algorithm or ("minimax" if self.v_alg.get() == "Minimax" else "alphabeta")
        d = depth or self._int(self.v_depth, "Depth", 1, 6)
        k = self._int(self.v_width, "Width K", 3, 14)
        defence = self._float(self.v_def, "Defence weight", 0.0, 5.0)
        tl = self._float(self.v_time, "Time limit", 0.0, 600.0)
        return Searcher(alg, d, k, defence, True, tl or None, progress)

    # ----------------------------------------------------------------- game
    def new_game(self):
        """Start a new game with the selected board size and heuristic."""
        if self.thinking:
            return
        try:
            n = self._int(self.v_size, "Board size", 6, 25)
        except ValueError:
            return
        self.game = Game(n, PRESETS[self.v_heur.get()])
        self.hint = self.preview = None
        self.stats_log = []
        self.v_info.set("No AI move yet.")
        self.tree.delete(*self.tree.get_children())
        self.progress["value"] = 0
        self.redraw()
        self.update_status()
        self.after(100, self.maybe_ai)

    def ai_color_turn(self):
        """True if the side to move is controlled by the AI."""
        mode = self.v_mode.get()
        if mode == "AI vs AI":
            return True
        if mode == "Human vs Human":
            return False
        human = BLACK if self.v_human.get() == "Black" else WHITE
        return self.game.to_move != human

    def update_status(self):
        """Refresh the status line."""
        g = self.game
        if g.winner:
            self.v_status.set("%s wins with six in a row!" % ("Black" if g.winner == 1 else "White"))
        elif g.draw:
            self.v_status.set("Draw: the board is full.")
        else:
            who = "Black" if g.to_move == BLACK else "White"
            tag = " (AI thinking...)" if self.thinking else ""
            self.v_status.set("%s to place %d stone(s)%s" % (who, g.stones_left, tag))

    def on_click(self, event):
        """Handle a human click: place a stone if it is a human's turn."""
        g = self.game
        if g.over or self.thinking or self.ai_color_turn():
            return
        cell = self.pixel_to_cell(event.x, event.y)
        if cell is None:
            return
        try:
            g.play(cell)
        except ValueError as e:
            self.v_status.set(str(e))
            return
        self.hint = None
        self.redraw()
        self.update_status()
        self.check_end()
        self.after(50, self.maybe_ai)

    def check_end(self):
        """Show a dialog when the game has ended."""
        if self.game.over:
            messagebox.showinfo("Game over", self.v_status.get())

    def maybe_ai(self):
        """Start an AI search if it is the AI's turn."""
        if self.game.over or self.thinking or not self.ai_color_turn():
            return
        self.ai_move_now()

    def undo_turn(self):
        """Take back one turn (both stones) and, in Human-vs-AI, the AI's reply too."""
        if self.thinking or not self.game.history:
            return
        g = self.game
        who = g.to_move
        g.undo(1)
        while g.history and g.to_move == who and g.stones_left != (1 if len(g.history) == 0 else 2):
            g.undo(1)
        if self.v_mode.get() == "Human vs AI" and g.history and self.ai_color_turn():
            ai = g.to_move
            g.undo(1)
            while g.history and g.history[-1][0] == ai:
                g.undo(1)
        self.hint = None
        self.redraw()
        self.update_status()

    # ------------------------------------------------------------------- AI
    def start_search(self, searcher, for_hint):
        """Run ``searcher`` in a worker thread on a copy of the board."""
        g = self.game
        board = g.board.copy()
        board.defence = searcher.defence
        player, stones = g.to_move, g.stones_left
        self.thinking = True
        self.progress["value"] = 0
        self.progress["maximum"] = 1
        self.tree.delete(*self.tree.get_children())
        self.update_status()

        def progress(done, total, turn, val):
            self.q.put(("progress", done, total, turn, val))

        searcher.progress_cb = progress

        def work():
            try:
                res = searcher.best_turn(board, player, stones)
                self.q.put(("done", res, for_hint, player, searcher))
            except Exception as exc:                      # report errors in the GUI thread
                self.q.put(("error", str(exc)))

        threading.Thread(target=work, daemon=True).start()
        self.after(40, self.poll)

    def poll(self):
        """Process messages from the search thread (progress, result, errors)."""
        try:
            while True:
                msg = self.q.get_nowait()
                if msg[0] == "progress":
                    _, done, total, turn, val = msg
                    self.progress["maximum"] = total
                    self.progress["value"] = done
                    self.preview = turn
                    self.redraw()
                elif msg[0] == "error":
                    self.thinking = False
                    messagebox.showerror("Search error", msg[1])
                    self.update_status()
                    return
                else:
                    self.finish_search(*msg[1:])
                    return
        except queue.Empty:
            pass
        if self.thinking:
            self.after(40, self.poll)

    def finish_search(self, res, for_hint, player, searcher):
        """Apply or display the result of a finished search."""
        self.thinking = False
        self.preview = None
        n = self.game.n
        s = res.stats
        ranked = sorted(res.root_moves, key=lambda x: -x[1])[:10]
        self.tree.delete(*self.tree.get_children())
        for turn, val in ranked:
            self.tree.insert("", "end", values=(" + ".join(cell_name(n, c) for c in turn), "%.0f" % val))
        self.v_info.set("%s depth %d (done %d), K=%d | value %.0f | nodes %d | cut-offs %d | %.3f s" % (
            searcher.algorithm, searcher.depth, s.depth_done, searcher.width, res.value,
            s.nodes, s.cutoffs, s.seconds))
        row = {"move_no": len(self.game.history), "player": player, "algorithm": searcher.algorithm,
               "depth": searcher.depth, "width": searcher.width, "value": res.value,
               "nodes": s.nodes, "cutoffs": s.cutoffs, "seconds": round(s.seconds, 4),
               "turn": " ".join(cell_name(n, c) for c in res.turn)}
        self.stats_log.append(row)
        if for_hint:
            self.hint = res.turn
            self.redraw()
            self.update_status()
            return
        self.hint = None
        for c in res.turn:
            if self.game.over:
                break
            self.game.play(c)
        self.redraw()
        self.update_status()
        self.check_end()
        if self.v_mode.get() == "AI vs AI":
            self.after(250, self.maybe_ai)
        else:
            self.after(50, self.maybe_ai)

    def ai_move_now(self):
        """Let the AI play the current turn (also works for the human's side)."""
        if self.thinking or self.game.over:
            return
        try:
            s = self.make_searcher()
        except ValueError:
            return
        self.start_search(s, for_hint=False)

    def request_hint(self):
        """Show the AI's suggestion for the side to move without playing it."""
        if self.thinking or self.game.over:
            return
        try:
            s = self.make_searcher()
        except ValueError:
            return
        self.start_search(s, for_hint=True)

    def on_tree_select(self, _event):
        """Preview the selected root turn on the board."""
        sel = self.tree.selection()
        if not sel:
            return
        name = self.tree.item(sel[0], "values")[0]
        n = self.game.n
        cells = []
        for part in name.split(" + "):
            c = COLS.index(part[0])
            r = n - int(part[1:])
            cells.append(r * n + c)
        self.hint = tuple(cells)
        self.redraw()

    # ---------------------------------------------------------------- drawing
    def layout(self):
        """Compute cell size and margin from the canvas size."""
        n = self.game.n
        w = max(self.canvas.winfo_width(), 300)
        h = max(self.canvas.winfo_height(), 300)
        self.margin = 26
        self.cell = max(12, min((w - 2 * self.margin) // max(n - 1, 1),
                                (h - 2 * self.margin) // max(n - 1, 1)))

    def xy(self, cell):
        """Pixel centre of a cell."""
        r, c = divmod(cell, self.game.n)
        return self.margin + c * self.cell, self.margin + r * self.cell

    def pixel_to_cell(self, x, y):
        """Map a pixel to the nearest intersection, or ``None`` if outside the board."""
        n = self.game.n
        c = round((x - self.margin) / self.cell)
        r = round((y - self.margin) / self.cell)
        if 0 <= r < n and 0 <= c < n:
            return r * n + c
        return None

    def redraw(self):
        """Redraw board, stones, markers and overlays."""
        cv = self.canvas
        cv.delete("all")
        self.layout()
        g, n, cs, m = self.game, self.game.n, self.cell, self.margin
        cv.create_rectangle(m - 14, m - 14, m + (n - 1) * cs + 14, m + (n - 1) * cs + 14,
                            fill=BOARD_BG, outline="#8a6d2f")
        for i in range(n):
            cv.create_line(m, m + i * cs, m + (n - 1) * cs, m + i * cs, fill="#5a4513")
            cv.create_line(m + i * cs, m, m + i * cs, m + (n - 1) * cs, fill="#5a4513")
            if cs >= 16:
                cv.create_text(m + i * cs, m - 18, text=COLS[i], font=("Arial", 8))
                cv.create_text(m - 20, m + i * cs, text=str(n - i), font=("Arial", 8))
        if self.v_cands.get():
            for c in g.board.candidates():
                x, y = self.xy(c)
                cv.create_oval(x - 2, y - 2, x + 2, y + 2, fill="#2a7fff", outline="")
        rad = cs * 0.44
        for c, v in enumerate(g.board.cells):
            if v:
                x, y = self.xy(c)
                cv.create_oval(x - rad, y - rad, x + rad, y + rad,
                               fill="black" if v == 1 else "white", outline="#222")
        last = [c for p, c in g.history[-2:]] if g.history else []
        if g.history:
            last_p = g.history[-1][0]
            last = [c for p, c in reversed(g.history) if p == last_p][:2 if len(g.history) > 1 else 1]
        for c in last:
            x, y = self.xy(c)
            cv.create_oval(x - 3, y - 3, x + 3, y + 3, fill="#e02020", outline="")
        for turn, color, dash in ((self.hint, "#16a34a", (4, 2)), (self.preview, "#f59e0b", (2, 2))):
            if turn:
                for c in turn:
                    x, y = self.xy(c)
                    cv.create_oval(x - rad, y - rad, x + rad, y + rad, outline=color, width=3, dash=dash)

    # ------------------------------------------------------------- compare
    def run_compare(self):
        """Run Minimax and Alpha-Beta at depths 1..D on the current position."""
        if self.thinking:
            return
        try:
            dmax = self._int(self.v_cmp_depth, "Max depth", 1, 4)
            self.make_searcher("alphabeta", 1)        # validates width/defence
        except ValueError:
            return
        if self.game.over:
            messagebox.showinfo("Compare", "The game is over; start a new game or undo.")
            return
        self.thinking = True
        self.cmp_tree.delete(*self.cmp_tree.get_children())
        self.cmp_rows = []
        self.cmp_msg.set("Running... (minimax at depth 4 can take several seconds)")
        player, stones = self.game.to_move, self.game.stones_left
        board = self.game.board.copy()
        n = self.game.n
        settings = (self._int(self.v_width, "Width K", 3, 14), self._float(self.v_def, "Defence", 0, 5))

        def work():
            for d in range(1, dmax + 1):
                for alg in ("minimax", "alphabeta"):
                    s = Searcher(alg, d, settings[0], settings[1])
                    tracemalloc.start()
                    res = s.best_turn(board, player, stones)
                    peak = tracemalloc.get_traced_memory()[1] / 1024.0
                    tracemalloc.stop()
                    self.q.put(("cmp", {"depth": d, "algorithm": alg, "value": res.value,
                                        "nodes": s.stats.nodes, "cutoffs": s.stats.cutoffs,
                                        "seconds": round(s.stats.seconds, 4), "kib": round(peak, 1),
                                        "turn": " ".join(cell_name(n, c) for c in res.turn)}))
            self.q.put(("cmp_done",))

        threading.Thread(target=work, daemon=True).start()
        self.after(100, self.poll_compare)

    def poll_compare(self):
        """Collect comparison rows from the worker thread."""
        try:
            while True:
                msg = self.q.get_nowait()
                if msg[0] == "cmp":
                    r = msg[1]
                    self.cmp_rows.append(r)
                    self.cmp_tree.insert("", "end", values=(
                        r["depth"], r["algorithm"], "%.0f" % r["value"], r["nodes"], r["cutoffs"],
                        r["seconds"], r["kib"]))
                    self.draw_compare()
                elif msg[0] == "cmp_done":
                    self.thinking = False
                    same = all(a["value"] == b["value"] and a["turn"] == b["turn"]
                               for a, b in zip(self.cmp_rows[::2], self.cmp_rows[1::2]))
                    self.cmp_msg.set("Finished. Same value and move for both algorithms: %s" %
                                     ("YES" if same else "NO"))
                    return
        except queue.Empty:
            pass
        self.after(100, self.poll_compare)

    def draw_compare(self):
        """Bar chart of node counts (log scale) for the comparison rows."""
        cv = self.cmp_canvas
        cv.delete("all")
        rows = self.cmp_rows
        if not rows:
            return
        import math
        w, h = 340, 220
        mx = max(math.log10(max(r["nodes"], 1)) for r in rows) + 0.3
        depths = sorted({r["depth"] for r in rows})
        bw = (w - 60) / (len(depths) * 2.6)
        cv.create_text(170, 10, text="Nodes visited (log scale)", font=("Arial", 9, "bold"))
        for i, d in enumerate(depths):
            for j, (alg, col) in enumerate((("minimax", "#d9534f"), ("alphabeta", "#2a7fff"))):
                rr = [r for r in rows if r["depth"] == d and r["algorithm"] == alg]
                if not rr:
                    continue
                v = math.log10(max(rr[0]["nodes"], 1)) + 0.15
                x0 = 40 + i * bw * 2.6 + j * bw
                y1 = h - 25
                y0 = y1 - (v / mx) * (h - 60)
                cv.create_rectangle(x0, y0, x0 + bw, y1, fill=col, outline="")
                cv.create_text(x0 + bw / 2, y0 - 7, text=str(rr[0]["nodes"]), font=("Arial", 7))
            cv.create_text(40 + i * bw * 2.6 + bw, h - 12, text="depth %d" % d, font=("Arial", 8))
        cv.create_rectangle(200, 22, 210, 32, fill="#d9534f", outline="")
        cv.create_text(240, 27, text="Minimax", font=("Arial", 8))
        cv.create_rectangle(270, 22, 280, 32, fill="#2a7fff", outline="")
        cv.create_text(310, 27, text="Alpha-Beta", font=("Arial", 8))

    # ---------------------------------------------------------------- export
    def _ask_save(self, ext, label):
        """Ask for a file name; returns ``None`` if the dialog is cancelled."""
        return filedialog.asksaveasfilename(defaultextension=ext, filetypes=[(label, "*" + ext)])

    def save_game(self):
        """Save the game record (moves and settings) as JSON."""
        path = self._ask_save(".json", "JSON")
        if not path:
            return
        g = self.game
        data = {"board_size": g.n, "heuristic": self.v_heur.get(), "winner": g.winner,
                "moves": [{"player": p, "cell": c, "name": cell_name(g.n, c)} for p, c in g.history]}
        try:
            with open(path, "w") as f:
                json.dump(data, f, indent=1)
        except OSError as e:
            messagebox.showerror("Save failed", str(e))

    def export_moves(self):
        """Export the move list as CSV."""
        path = self._ask_save(".csv", "CSV")
        if not path:
            return
        g = self.game
        try:
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["no", "player", "cell"])
                for i, (p, c) in enumerate(g.history, 1):
                    w.writerow([i, "Black" if p == 1 else "White", cell_name(g.n, c)])
        except OSError as e:
            messagebox.showerror("Export failed", str(e))

    def export_stats(self):
        """Export per-move AI statistics as CSV."""
        if not self.stats_log:
            messagebox.showinfo("Export", "No AI statistics recorded yet.")
            return
        self._write_dicts(self.stats_log)

    def export_compare(self):
        """Export the comparison table as CSV."""
        if not self.cmp_rows:
            messagebox.showinfo("Export", "Run a comparison first.")
            return
        self._write_dicts(self.cmp_rows)

    def _write_dicts(self, rows):
        """Write a list of dictionaries to a CSV file chosen by the user."""
        path = self._ask_save(".csv", "CSV")
        if not path:
            return
        try:
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
        except OSError as e:
            messagebox.showerror("Export failed", str(e))

    def export_png(self):
        """Render the current position to a PNG image (needs Pillow)."""
        path = self._ask_save(".png", "PNG")
        if not path:
            return
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            messagebox.showerror("Export failed", "Pillow is not installed (pip install pillow).")
            return
        g, n, cs, m = self.game, self.game.n, 36, 40
        size = 2 * m + (n - 1) * cs
        img = Image.new("RGB", (size, size), BOARD_BG)
        d = ImageDraw.Draw(img)
        for i in range(n):
            d.line([(m, m + i * cs), (m + (n - 1) * cs, m + i * cs)], fill="#5a4513")
            d.line([(m + i * cs, m), (m + i * cs, m + (n - 1) * cs)], fill="#5a4513")
        for c, v in enumerate(g.board.cells):
            if v:
                r, cc = divmod(c, n)
                x, y = m + cc * cs, m + r * cs
                d.ellipse([x - 15, y - 15, x + 15, y + 15], fill="black" if v == 1 else "white", outline="#222")
        try:
            img.save(path)
        except OSError as e:
            messagebox.showerror("Export failed", str(e))


def run():
    """Create and run the application."""
    App().mainloop()
