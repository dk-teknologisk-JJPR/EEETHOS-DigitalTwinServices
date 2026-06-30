"""
Parameter definition module for sensitivity analysis.
"""

from dataclasses import dataclass, field
from typing import Optional, Callable, List, Dict, Any, Union
import numpy as np
from scipy import stats


@dataclass
class Parameter:
    """
    Represents a model parameter for sensitivity analysis.
    
    Attributes:
        name: Parameter identifier (must match model input key)
        min_value: Minimum value of the parameter
        max_value: Maximum value of the parameter
        distribution: Probability distribution ('uniform', 'normal', 'lognormal', 
                      'triangular', 'beta', or scipy.stats distribution)
        dist_params: Additional distribution parameters (e.g., {'loc': 0, 'scale': 1})
        description: Optional description of the parameter
        unit: Optional unit of measurement
    """
    name: str
    min_value: float
    max_value: float
    distribution: Union[str, Any] = 'uniform'
    dist_params: Dict[str, float] = field(default_factory=dict)
    description: str = ""
    unit: str = ""
    
    def __post_init__(self):
        if self.min_value >= self.max_value:
            raise ValueError(
                f"Parameter '{self.name}': min_value ({self.min_value}) "
                f"must be less than max_value ({self.max_value})"
            )
        self._setup_distribution()
    
    def _setup_distribution(self):
        """Setup the probability distribution for sampling."""
        if isinstance(self.distribution, str):
            dist_name = self.distribution.lower()
            
            if dist_name == 'uniform':
                self._dist = stats.uniform(
                    loc=self.min_value, 
                    scale=self.max_value - self.min_value
                )
            elif dist_name == 'normal' or dist_name == 'gaussian':
                # Truncated normal within bounds
                mean = self.dist_params.get('mean', (self.min_value + self.max_value) / 2)
                std = self.dist_params.get('std', (self.max_value - self.min_value) / 6)
                a = (self.min_value - mean) / std
                b = (self.max_value - mean) / std
                self._dist = stats.truncnorm(a, b, loc=mean, scale=std)
            elif dist_name == 'lognormal':
                # Log-normal truncated to bounds
                s = self.dist_params.get('s', 0.5)
                scale = self.dist_params.get('scale', np.exp((np.log(self.min_value) + np.log(self.max_value)) / 2))
                self._dist = stats.lognorm(s=s, scale=scale)
            elif dist_name == 'triangular':
                mode = self.dist_params.get('mode', (self.min_value + self.max_value) / 2)
                c = (mode - self.min_value) / (self.max_value - self.min_value)
                self._dist = stats.triang(
                    c, 
                    loc=self.min_value, 
                    scale=self.max_value - self.min_value
                )
            elif dist_name == 'beta':
                a = self.dist_params.get('a', 2)
                b = self.dist_params.get('b', 2)
                self._dist = stats.beta(
                    a, b, 
                    loc=self.min_value, 
                    scale=self.max_value - self.min_value
                )
            else:
                raise ValueError(f"Unknown distribution: {dist_name}")
        else:
            # Assume it's a scipy.stats distribution
            self._dist = self.distribution
    
    def sample(self, n: int, random_state: Optional[int] = None) -> np.ndarray:
        """
        Generate n samples from the parameter distribution.
        
        Args:
            n: Number of samples
            random_state: Random seed for reproducibility
            
        Returns:
            Array of n samples
        """
        if random_state is not None:
            np.random.seed(random_state)
        
        samples = self._dist.rvs(size=n)
        # Clip to bounds (for distributions that may exceed bounds)
        return np.clip(samples, self.min_value, self.max_value)
    
    def ppf(self, q: np.ndarray) -> np.ndarray:
        """
        Percent point function (inverse CDF) for the parameter.
        
        Args:
            q: Quantile values in [0, 1]
            
        Returns:
            Parameter values corresponding to the quantiles
        """
        values = self._dist.ppf(q)
        return np.clip(values, self.min_value, self.max_value)
    
    def normalize(self, value: float) -> float:
        """Normalize value to [0, 1] range."""
        return (value - self.min_value) / (self.max_value - self.min_value)
    
    def denormalize(self, value: float) -> float:
        """Denormalize value from [0, 1] to parameter range."""
        return value * (self.max_value - self.min_value) + self.min_value


class ParameterSpace:
    """
    Collection of parameters defining the input space for sensitivity analysis.
    """
    
    def __init__(self, parameters: Optional[List[Parameter]] = None):
        """
        Initialize parameter space.
        
        Args:
            parameters: List of Parameter objects
        """
        self._parameters: Dict[str, Parameter] = {}
        if parameters:
            for param in parameters:
                self.add_parameter(param)
    
    def add_parameter(self, parameter: Parameter) -> None:
        """Add a parameter to the space."""
        if parameter.name in self._parameters:
            raise ValueError(f"Parameter '{parameter.name}' already exists")
        self._parameters[parameter.name] = parameter
    
    def add_parameters(self, parameters: List[Parameter]) -> None:
        """Add multiple parameters."""
        for param in parameters:
            self.add_parameter(param)
    
    def remove_parameter(self, name: str) -> None:
        """Remove a parameter by name."""
        if name in self._parameters:
            del self._parameters[name]
    
    def get_parameter(self, name: str) -> Parameter:
        """Get a parameter by name."""
        return self._parameters[name]
    
    @property
    def parameters(self) -> List[Parameter]:
        """Get list of all parameters."""
        return list(self._parameters.values())
    
    @property
    def names(self) -> List[str]:
        """Get list of parameter names."""
        return list(self._parameters.keys())
    
    @property
    def n_parameters(self) -> int:
        """Get number of parameters."""
        return len(self._parameters)
    
    @property
    def bounds(self) -> np.ndarray:
        """Get bounds as numpy array of shape (n_parameters, 2)."""
        return np.array([
            [p.min_value, p.max_value] for p in self._parameters.values()
        ])
    
    def sample(self, n: int, random_state: Optional[int] = None) -> np.ndarray:
        """
        Generate samples from the parameter space.
        
        Args:
            n: Number of samples
            random_state: Random seed
            
        Returns:
            Array of shape (n, n_parameters)
        """
        samples = np.zeros((n, self.n_parameters))
        for i, param in enumerate(self._parameters.values()):
            samples[:, i] = param.sample(n, random_state=random_state)
        return samples
    
    def samples_to_dict(self, samples: np.ndarray) -> List[Dict[str, float]]:
        """
        Convert sample array to list of dictionaries.
        
        Args:
            samples: Array of shape (n, n_parameters) or (n_parameters,)
            
        Returns:
            List of dictionaries with parameter names as keys
        """
        if samples.ndim == 1:
            samples = samples.reshape(1, -1)
        
        return [
            {name: samples[i, j] for j, name in enumerate(self.names)}
            for i in range(samples.shape[0])
        ]
    
    def dict_to_samples(self, param_dicts: List[Dict[str, float]]) -> np.ndarray:
        """
        Convert list of dictionaries to sample array.
        
        Args:
            param_dicts: List of dictionaries with parameter values
            
        Returns:
            Array of shape (n, n_parameters)
        """
        n = len(param_dicts)
        samples = np.zeros((n, self.n_parameters))
        for i, d in enumerate(param_dicts):
            for j, name in enumerate(self.names):
                samples[i, j] = d[name]
        return samples
    
    def __len__(self) -> int:
        return self.n_parameters
    
    def __iter__(self):
        return iter(self._parameters.values())
    
    def __repr__(self) -> str:
        return f"ParameterSpace({self.n_parameters} parameters: {self.names})"