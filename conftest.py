"""Garante importabilidade do pacote nos testes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))