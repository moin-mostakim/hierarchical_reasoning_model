"""
Hierarchical Reasoning Model (HRM)
A recurrent architecture with high-level and low-level modules for complex reasoning tasks.
"""

from .model import HRM
from .high_level_module import HighLevelModule
from .low_level_module import LowLevelModule

__all__ = ['HRM', 'HighLevelModule', 'LowLevelModule']

