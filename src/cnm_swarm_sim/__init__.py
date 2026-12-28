"""Lightweight shared-world simulation for compositional navigation memory."""

from .config import EnvConfig
from .env import CNMSwarmEnv, EnvSnapshot

__all__ = ["CNMSwarmEnv", "EnvConfig", "EnvSnapshot"]
__version__ = "1.1.0"

