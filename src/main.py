"""Entry point of the Connect-6 application.  Run:  python main.py"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from connect6.gui import run  # noqa: E402

if __name__ == "__main__":
    run()
