"""Deprecated import path. The trainer lives in training/train.py; all stages use it."""
from .train import *  # noqa: F401,F403
from .train import main  # noqa: F401

if __name__ == '__main__':
    main()
