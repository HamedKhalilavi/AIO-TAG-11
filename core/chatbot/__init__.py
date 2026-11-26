"""NEXORA Assistant: multilingual chatbot for Fashion Vision AI.

Entry points:
    python chat.py                 # interactive terminal chat
    python main.py --stage chat    # same, through the pipeline runner
"""
from .engine import ChatEngine  # noqa: F401

__all__ = ["ChatEngine"]
