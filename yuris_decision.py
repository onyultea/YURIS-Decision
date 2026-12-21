"""YURIS-Decision inference — the public entry point.

    from yuris_decision import YurisDecision
    m = YurisDecision("onyul-ai/YURIS-Decision")

The implementation lives in yuris_xl.py, which keeps its original file name; this module gives the model its release name and
re-exports the helpers.
"""
from yuris_xl import *  # noqa: F401,F403
from yuris_xl import YurisXL as YurisDecision  # noqa: F401
