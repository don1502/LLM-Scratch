"""
Shared pytest configuration for the backend test suite.

The backend modules import each other as top-level packages
(e.g. ``from transformer.feedForward import FeedForward``), so the
backend directory must be on ``sys.path`` when the tests run.
"""

import os
import sys

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)
