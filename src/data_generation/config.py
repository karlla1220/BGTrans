"""Configuration constants for data generation module."""

from pathlib import Path

# Project root path for consistent data folder referencing
PROJECT_ROOT = Path(__file__).parent.parent.parent

# Minimal English stop words used for query preprocessing
STOP_WORDS: set[str] = frozenset([
    "a", "an", "and", "are", "as", "at", "be", "but", "by",
    "for", "if", "in", "into", "is", "it",
    "no", "not", "of", "on", "or", "such",
    "that", "the", "their", "then", "there", "these",
    "they", "this", "to", "was", "will", "with"
])
