"""Fija la raíz del proyecto como carpeta de trabajo (permite ejecutar desde VS Code o desde src/)."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8")  # evita UnicodeEncodeError en consolas Windows
