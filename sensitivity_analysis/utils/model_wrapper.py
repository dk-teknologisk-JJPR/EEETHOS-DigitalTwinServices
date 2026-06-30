"""
Model wrapper utilities for connecting external models to sensitivity analysis.
"""

from typing import Callable, Dict, Any, List, Optional
import numpy as np
import importlib.util
import sys


class ModelWrapper:
    """
    Wrapper to standardize model interfaces for sensitivity analysis.
    """
    
    def __init__(self, 
                 model_class: Any = None,
                 model_function: Callable = None,
                 output_extractors: Dict[str, Callable] = None,
                 init_kwargs: Dict[str, Any] = None):
        """
        Initialize model wrapper.
        
        Args:
            model_class: Class to instantiate for each evaluation
            model_function: Direct function to call
            output_extractors: Dict mapping output names to extraction functions
            init_kwargs: Additional kwargs for model class initialization
        """
        self.model_class = model_class
        self.model_function = model_function
        self.output_extractors = output_extractors or {}
        self.init_kwargs = init_kwargs or {}
        
        if model_class is None and model_function is None:
            raise ValueError("Must provide either model_class or model_function")
    
    def __call__(self, inputs: Dict[str, float]) -> Dict[str, float]:
        """
        Evaluate model with given inputs.
        
        Args:
            inputs: Dictionary of input parameters
            
        Returns:
            Dictionary of output values
        """
        if self.model_function is not None:
            result = self.model_function(inputs)
        else:
            # Instantiate class and run
            model = self.model_class(inputs=inputs, **self.init_kwargs)
            result = model.calculate()
        
        # Extract outputs
        outputs = {}
        for name, extractor in self.output_extractors.items():
            try:
                outputs[name] = extractor(result)
            except Exception as e:
                outputs[name] = np.nan
        
        return outputs
    
    @staticmethod
    def load_model_from_file(filepath: str, class_name: str) -> Any:
        """
        Dynamically load a model class from a Python file.
        
        Args:
            filepath: Path to Python file
            class_name: Name of the class to load
            
        Returns:
            Loaded class
        """
        spec = importlib.util.spec_from_file_location("model_module", filepath)
        module = importlib.util.module_from_spec(spec)
        sys.modules["model_module"] = module
        spec.loader.exec_module(module)
        return getattr(module, class_name)
