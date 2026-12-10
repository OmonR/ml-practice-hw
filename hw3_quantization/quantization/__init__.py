"""Векторная квантизация: PQ/OPQ, RVQ/AQ, TQ."""

from quantization.additive import AdditiveQuantizer, ResidualQuantizer
from quantization.base import Quantizer, squared_error
from quantization.product import OptimizedProductQuantizer, ProductQuantizer
from quantization.tree import OptimizedTreeQuantizer, TreeQuantizer

__all__ = [
    "AdditiveQuantizer",
    "OptimizedProductQuantizer",
    "OptimizedTreeQuantizer",
    "ProductQuantizer",
    "Quantizer",
    "ResidualQuantizer",
    "TreeQuantizer",
    "squared_error",
]
