"""IPython extension for the existing KAI notebook CLI relay.

From the checkout, load once per kernel: `%load_ext training.notebook`.
Then use `%kai verify cpt --kai` (or any other ordinary KAI CLI command).
"""
from pathlib import Path
import shlex
import sys

from .progress_style import run_in_notebook


def _argv(line, checkout):
    # Choose the checkout environment explicitly: a notebook kernel often
    # uses a different interpreter or is itself already inside a venv.
    python = checkout / '.venv' / 'bin' / 'python'
    if not python.is_file() or not (python.parent.parent / 'pyvenv.cfg').is_file():
        python = sys.executable
    return [str(python), str(checkout / 'kai'), *shlex.split(line)]


def kai(line):
    """Run the normal KAI CLI while the live kernel owns cell output."""
    checkout = Path(__file__).resolve().parents[1]
    run_in_notebook(_argv(line, checkout))


def load_ipython_extension(ipython):
    existing = ipython.magics_manager.magics['line'].get('kai')
    if existing is not None and existing is not kai:
        raise RuntimeError('The %kai line magic is already registered by another extension.')
    ipython.register_magic_function(kai, magic_kind='line', magic_name='kai')


def unload_ipython_extension(ipython):
    magics = ipython.magics_manager.magics['line']
    if magics.get('kai') is kai:
        del magics['kai']
