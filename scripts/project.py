#!/usr/bin/env python3
"""Minimal project utilities: doctor, paths, check."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.runtime.check import main

if __name__ == '__main__':
    main()
