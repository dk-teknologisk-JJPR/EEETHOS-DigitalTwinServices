"""
Morris Method (Elementary Effects) implementation.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass
from .parameter import ParameterSpace
from .sampler import Sampler


@dataclass
class MorrisResults:
    """Results from Morris sensitivity analysis."""
    parameter_names: List[str]
    mu: np.ndarray  # Mean of elementary effects
    mu_star: np.ndarray  # Mean of absolute elementary effects
    sigma: np.ndarray  # Standard deviation of elementary effects
    elementary_effects: Dict[str, np.ndarray]  # EE for each parameter
    n_trajectories: int
    n_levels: int
    
    def get_rankings(self, metric: str = 'mu_star') -> List[Tuple[str, float]]:
        """
        Get parameters ranked by importance.
        
        Args:
            metric: Ranking metric ('mu_star', 'sigma', or 'mu_star_sigma')
            
        Returns:
            List of (parameter_name, metric_value) tuples, sorted descending
        """
        if metric == 'mu_star':
            values = self.mu_star
        elif metric == 'sigma':
            values = self.sigma
        elif metric == 'mu_star_sigma':
            values = np.sqrt(self.mu_star**2 + self.sigma**2)
        else:
            raise ValueError(f"Unknown metric: {metric}")
        
        rankings = list(zip(self.parameter_names, values))
        return sorted(rankings, key=lambda x: x[1], reverse=True)
    
    def to_dict(self) -> Dict:
        """Convert results to dictionary."""
        return {
            'parameter_names': self.parameter_names,
            'mu': self.mu.tolist(),
            'mu_star': self.mu_star.tolist(),
            'sigma': self.sigma.tolist(),
            'n_trajectories': self.n_trajectories,
            'n_levels': self.n_levels
        }


class MorrisAnalyzer:
    """
    Morris Method sensitivity analyzer.
    
    The Morris method is a screening method that identifies which input
    parameters have:
    - Negligible effects
    - Linear and additive effects
    - Nonlinear or interaction effects
    
    Key metrics:
    - μ* (mu_star): Mean of absolute elementary effects - measures overall importance
    - σ (sigma): Standard deviation of EE - measures nonlinearity/interactions
    """
    
    def __init__(self, parameter_space: ParameterSpace,
                 n_trajectories: int = 10,
                 n_levels: int = 4,
                 random_state: Optional[int] = None):
        """
        Initialize Morris analyzer.
        
        Args:
            parameter_space: ParameterSpace defining input parameters
            n_trajectories: Number of trajectories (r), typically 10-50
            n_levels: Number of grid levels (p), typically 4-10
            random_state: Random seed for reproducibility
        """
        self.parameter_space = parameter_space
        self.n_trajectories = n_trajectories
        self.n_levels = n_levels
        self.random_state = random_state
        
        self._samples = None
        self._trajectory_indices = None
    
    def generate_samples(self) -> np.ndarray:
        """
        Generate Morris trajectory samples.
        
        Returns:
            Array of normalized samples in [0, 1] space
        """
        samples, indices = Sampler.morris_trajectories(
            n_trajectories=self.n_trajectories,
            n_dimensions=self.parameter_space.n_parameters,
            n_levels=self.n_levels,
            random_state=self.random_state
        )
        self._samples = samples
        self._trajectory_indices = indices
        return samples
    
    def transform_samples(self, samples: np.ndarray) -> np.ndarray:
        """
        Transform normalized samples to parameter space.
        
        Args:
            samples: Normalized samples in [0, 1]
            
        Returns:
            Samples in actual parameter ranges
        """
        transformed = np.zeros_like(samples)
        for i, param in enumerate(self.parameter_space.parameters):
            transformed[:, i] = param.ppf(samples[:, i])
        return transformed
    
    def get_sample_points(self) -> Tuple[np.ndarray, List[Dict[str, float]]]:
        """
        Get sample points for model evaluation.
        
        Returns:
            Tuple of (sample_array, list_of_dicts)
        """
        if self._samples is None:
            self.generate_samples()
        
        transformed = self.transform_samples(self._samples)
        dicts = self.parameter_space.samples_to_dict(transformed)
        
        return transformed, dicts
    
    def analyze(self, model_outputs: np.ndarray) -> MorrisResults:
        """
        Compute Morris sensitivity indices from model outputs.
        """
        print("[DEBUG - MorrisAnalyzer.analyze] Entered analyze()")

        if self._samples is None or self._trajectory_indices is None:
            raise RuntimeError("Must call generate_samples() or get_sample_points() first")
        
        if model_outputs.ndim == 1:
            model_outputs = model_outputs.reshape(-1, 1)
        
        n_params = self.parameter_space.n_parameters
        n_outputs = model_outputs.shape[1]

        print(f"[DEBUG - MorrisAnalyzer.analyze] n_params={n_params}, n_outputs={n_outputs}, "
              f"n_trajectories={self.n_trajectories}")
        
        elementary_effects = {name: [] for name in self.parameter_space.names}
        
        delta = self.n_levels / (2 * (self.n_levels - 1))
        
        for t in range(self.n_trajectories):
            print(f"[DEBUG - MorrisAnalyzer.analyze] Processing trajectory {t+1}/{self.n_trajectories}")
            mask = self._trajectory_indices == t
            traj_samples = self._samples[mask]
            traj_outputs = model_outputs[mask]
            
            for i in range(n_params):
                diffs = np.abs(np.diff(traj_samples[:, i]))
                step_idx = np.where(diffs > 0.01)[0]
                
                if len(step_idx) > 0:
                    idx = step_idx[0]
                    delta_y = traj_outputs[idx + 1] - traj_outputs[idx]
                    delta_x = traj_samples[idx + 1, i] - traj_samples[idx, i]
                    
                    param = self.parameter_space.get_parameter(
                        self.parameter_space.names[i]
                    )
                    scale = param.max_value - param.min_value
                    
                    ee = (delta_y / delta_x) * scale
                    elementary_effects[self.parameter_space.names[i]].append(ee)
                else:
                    print(f"[DEBUG - MorrisAnalyzer.analyze] No step for param index {i} in trajectory {t}")
        
        print("[DEBUG - MorrisAnalyzer.analyze] Finished computing elementary effects")

        # Compute statistics
        mu = np.zeros((n_params, n_outputs))
        mu_star = np.zeros((n_params, n_outputs))
        sigma = np.zeros((n_params, n_outputs))
        
        for i, name in enumerate(self.parameter_space.names):
            ee_array = np.array(elementary_effects[name])
            if len(ee_array) > 0:
                mu[i] = np.mean(ee_array, axis=0)
                mu_star[i] = np.mean(np.abs(ee_array), axis=0)
                sigma[i] = np.std(ee_array, axis=0, ddof=1) if len(ee_array) > 1 else 0
            else:
                print(f"[DEBUG - MorrisAnalyzer.analyze] No EE for parameter '{name}'")

        if n_outputs == 1:
            mu = mu.squeeze()
            mu_star = mu_star.squeeze()
            sigma = sigma.squeeze()

        print("[DEBUG - MorrisAnalyzer.analyze] Returning MorrisResults")
        
        return MorrisResults(
            parameter_names=self.parameter_space.names,
            mu=mu,
            mu_star=mu_star,
            sigma=sigma,
            elementary_effects=elementary_effects,
            n_trajectories=self.n_trajectories,
            n_levels=self.n_levels
        )

    
    @property
    def n_samples(self) -> int:
        """Total number of model evaluations required."""
        return self.n_trajectories * (self.parameter_space.n_parameters + 1)
