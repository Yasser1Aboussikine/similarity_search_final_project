"""Similarity Search Engine (Member 2).

Pure NumPy + FAISS-CPU similarity retrieval package providing uniform exact and
approximate nearest-neighbor indexes (Flat, custom Random-Hyperplane LSH, IVF,
HNSW), strict input/ID contracts, evaluation metrics, latency/memory benchmarks,
and experiment runners.
"""

from search.base import SearchIndex

__all__ = ["SearchIndex"]
