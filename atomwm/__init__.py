"""Atom, particle-resolved world models. Its versions are independent of Field."""

from fibwm import STEP_PS as STEP_PS, timing

NAME = "Atom"
VERSION = "1.4.2"
HISTORY = 16
HORIZON = 960
CLOCK = timing(HISTORY, HORIZON)
