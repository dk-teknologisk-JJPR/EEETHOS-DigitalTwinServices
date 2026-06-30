"""
Global Sensitivity Analysis Package

Supports Morris Method (Elementary Effects) and Sobol Indices
for identifying influential model parameters.
"""

from .core.parameter import Parameter, ParameterSpace
from .analysis.sensitivity_analyzer import SensitivityAnalyzer
from .analysis.results import SensitivityResults
from .visualization.plots import SensitivityPlotter

__version__ = "1.0.0"
__all__ = [
    "Parameter",
    "ParameterSpace", 
    "SensitivityAnalyzer",
    "SensitivityResults",
    "SensitivityPlotter"
]