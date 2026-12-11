# Connect-6 Player – Minimax, Alpha-Beta Pruning, Heuristic Evaluation
Logic & Artificial Intelligence (26CSCI05I), Phase 2 – Group 6, Project 2.

## Requirements
* Python 3.9+ **with Tkinter** (on Ubuntu/Debian: `sudo apt install python3-tk`; bundled with the python.org installers for Windows/macOS).
* `pip install -r requirements.txt` (only needed for PNG export and for plotting; the engine, GUI and tests need no third-party package).

## Run the application
```
cd src
python main.py
```
See `UserManual.pdf` for every GUI feature (board size, mode, algorithm, depth, width, heuristic, hint, undo, compare tab, export).

## Run the tests (19 unit tests)
```
cd src
python -m unittest discover -s tests
```

## Reproduce the experiments of the report
```
cd src/experiments
python run_experiments.py search      # Minimax vs alpha-beta, 3 sizes x 4 depths x 10 positions (~5 min)
python run_experiments.py ordering    # move-ordering ablation
python run_experiments.py width       # width K sweep
python run_experiments.py scale       # board sizes 9..25
python run_experiments.py memory      # tracemalloc peaks
python run_experiments.py tactics     # win / block success rates
python run_experiments.py games       # 20-game matches (~5 min)
python run_experiments.py heuristics  # heuristic presets round robin
python run_experiments.py identical   # minimax and alpha-beta play identical games
python run_experiments.py limit       # practical depth limits
```
Raw results are written to `data/results/*.json` (the files included were produced for the report).
Timings depend on the machine; node counts do not.

## Layout
```
src/main.py            entry point
src/connect6/board.py  board, windows, incremental heuristic, candidate set
src/connect6/search.py turn generation, Minimax, alpha-beta, iterative deepening
src/connect6/game.py   rules, players (random / search), play_game()
src/connect6/gui.py    Tkinter GUI
src/experiments/       experiment scripts
src/tests/             unit tests
data/results/          raw experiment results (JSON)
```

## Notes for the team
* Test positions are synthetic and reproducible (seeded); no external dataset is needed.
* Use Git for the project (`git init`, commit regularly, push to a shared remote); the commit history is part of the marking evidence and is **not** included here.
