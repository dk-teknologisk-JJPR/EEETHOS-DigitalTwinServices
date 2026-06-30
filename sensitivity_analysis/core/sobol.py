"""
Sobol Sensitivity Indices implementation.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from .parameter import ParameterSpace
from .sampler import Sampler


@dataclass
class SobolResults:
    """Results from Sobol sensitivity analysis."""
    parameter_names: List[str]
    S1: np.ndarray  # First-order indices
    S1_conf: np.ndarray  # First-order confidence intervals
    ST: np.ndarray  # Total-order indices
    ST_conf: np.ndarray  # Total-order confidence intervals
    S2: Optional[np.ndarray]  # Second-order indices (if computed)
    S2_conf: Optional[np.ndarray]  # Second-order confidence intervals
    n_samples: int
    
    def get_rankings(self, metric: str = 'ST') -> List[Tuple[str, float]]:
        """
        Get parameters ranked by importance.
        
        Args:
            metric: Ranking metric ('S1' or 'ST')
            
        Returns:
            List of (parameter_name, metric_value) tuples, sorted descending
        """
        if metric == 'S1':
            values = self.S1
        elif metric == 'ST':
            values = self.ST
        else:
            raise ValueError(f"Unknown metric: {metric}")
        
        rankings = list(zip(self.parameter_names, values))
        return sorted(rankings, key=lambda x: x[1], reverse=True)
    
    def get_interaction_strength(self) -> Dict[str, float]:
        """
        Compute interaction strength for each parameter.
        
        Interaction strength = ST - S1
        High values indicate strong interactions with other parameters.
        """
        interaction = self.ST - self.S1
        return dict(zip(self.parameter_names, interaction))
    
    def to_dict(self) -> Dict:
        """Convert results to dictionary."""
        result = {
            'parameter_names': self.parameter_names,
            'S1': self.S1.tolist(),
            'S1_conf': self.S1_conf.tolist(),
            'ST': self.ST.tolist(),
            'ST_conf': self.ST_conf.tolist(),
            'n_samples': self.n_samples
        }
        if self.S2 is not None:
            result['S2'] = self.S2.tolist()
            result['S2_conf'] = self.S2_conf.tolist()
        return result


class SobolAnalyzer:
    """
    Sobol Sensitivity Indices analyzer.
    
    Computes variance-based sensitivity indices:
    - S1 (First-order): Main effect of each parameter
    - ST (Total-order): Total effect including all interactions
    - S2 (Second-order): Pairwise interaction effects (optional)
    
    Uses Saltelli's sampling scheme for efficient estimation.
    """
    
    def __init__(self, parameter_space: ParameterSpace,
                 n_samples: int = 1024,
                 calc_second_order: bool = False,
                 random_state: Optional[int] = None,
                 n_bootstrap: int = 100,
                 confidence_level: float = 0.95):
        """
        Initialize Sobol analyzer.
        
        Args:
            parameter_space: ParameterSpace defining input parameters
            n_samples: Base sample size (N), preferably power of 2
            calc_second_order: Whether to compute second-order indices
            random_state: Random seed for reproducibility
            n_bootstrap: Number of bootstrap resamples for confidence intervals
            confidence_level: Confidence level for intervals
        """
        self.parameter_space = parameter_space
        self.n_samples = n_samples
        self.calc_second_order = calc_second_order
        self.random_state = random_state
        self.n_bootstrap = n_bootstrap
        self.confidence_level = confidence_level
        
        self._samples = None
    
    def generate_samples(self) -> np.ndarray:
        """
        Generate Saltelli sampling matrix.
        
        Returns:
            Array of normalized samples in [0, 1] space
        """
        self._samples = Sampler.saltelli_sample(
            n_samples=self.n_samples,
            n_dimensions=self.parameter_space.n_parameters,
            random_state=self.random_state,
            calc_second_order=self.calc_second_order
        )
        return self._samples
    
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
    
    def analyze(self, model_outputs: np.ndarray) -> SobolResults:
        """
        Compute Sobol sensitivity indices from model outputs.
        
        Args:
            model_outputs: Array of model outputs, shape (n_total_samples,)
            
        Returns:
            SobolResults object containing sensitivity indices
        """
        if self._samples is None:
            raise RuntimeError("Must call generate_samples() or get_sample_points() first")
        
        n_params = self.parameter_space.n_parameters
        N = self.n_samples
        
        # Separate outputs for A, B, and AB matrices
        Y_A = model_outputs[:N]
        Y_B = model_outputs[N:2*N]
        Y_AB = np.zeros((n_params, N))
        
        for i in range(n_params):
            start = (2 + i) * N
            Y_AB[i] = model_outputs[start:start + N]
        
        # For second-order indices
        Y_BA = None
        if self.calc_second_order:
            Y_BA = np.zeros((n_params, N))
            for i in range(n_params):
                start = (2 + n_params + i) * N
                Y_BA[i] = model_outputs[start:start + N]
        
        # Compute indices using Jansen estimator
        S1, S1_conf = self._compute_first_order(Y_A, Y_B, Y_AB)
        ST, ST_conf = self._compute_total_order(Y_A, Y_B, Y_AB)
        
        S2, S2_conf = None, None
        if self.calc_second_order and Y_BA is not None:
            S2, S2_conf = self._compute_second_order(Y_A, Y_B, Y_AB, Y_BA)
        
        return SobolResults(
            parameter_names=self.parameter_space.names,
            S1=S1,
            S1_conf=S1_conf,
            ST=ST,
            ST_conf=ST_conf,
            S2=S2,
            S2_conf=S2_conf,
            n_samples=self.n_samples
        )
    
    def _compute_first_order(self, Y_A: np.ndarray, Y_B: np.ndarray,
                             Y_AB: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute first-order Sobol indices using Jansen estimator."""
        n_params = Y_AB.shape[0]
        N = len(Y_A)
        
        # Total variance
        f0_sq = ((Y_A.mean() + Y_B.mean()) / 2) ** 2
        var_total = np.var(np.concatenate([Y_A, Y_B]), ddof=1)
        
        S1 = np.zeros(n_params)
        S1_conf = np.zeros(n_params)
        
        for i in range(n_params):
            # Jansen estimator for first-order
            Vi = np.mean(Y_B * (Y_AB[i] - Y_A))
            S1[i] = Vi / var_total if var_total > 0 else 0
            
            # Bootstrap confidence interval
            if self.n_bootstrap > 0:
                S1_boot = []
                for _ in range(self.n_bootstrap):
                    idx = np.random.choice(N, N, replace=True)
                    var_boot = np.var(np.concatenate([Y_A[idx], Y_B[idx]]), ddof=1)
                    Vi_boot = np.mean(Y_B[idx] * (Y_AB[i, idx] - Y_A[idx]))
                    S1_boot.append(Vi_boot / var_boot if var_boot > 0 else 0)
                
                alpha = 1 - self.confidence_level
                S1_conf[i] = np.percentile(S1_boot, 100 * (1 - alpha/2)) - \
                             np.percentile(S1_boot, 100 * alpha/2)
        
        return S1, S1_conf
    
    def _compute_total_order(self, Y_A: np.ndarray, Y_B: np.ndarray,
                             Y_AB: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute total-order Sobol indices using Jansen estimator."""
        n_params = Y_AB.shape[0]
        N = len(Y_A)
        
        # Total variance
        var_total = np.var(np.concatenate([Y_A, Y_B]), ddof=1)
        
        ST = np.zeros(n_params)
        ST_conf = np.zeros(n_params)
        
        for i in range(n_params):
            # Jansen estimator for total-order
            VTi = 0.5 * np.mean((Y_A - Y_AB[i]) ** 2)
            ST[i] = VTi / var_total if var_total > 0 else 0
            
            # Bootstrap confidence interval
            if self.n_bootstrap > 0:
                ST_boot = []
                for _ in range(self.n_bootstrap):
                    idx = np.random.choice(N, N, replace=True)
                    var_boot = np.var(np.concatenate([Y_A[idx], Y_B[idx]]), ddof=1)
                    VTi_boot = 0.5 * np.mean((Y_A[idx] - Y_AB[i, idx]) ** 2)
                    ST_boot.append(VTi_boot / var_boot if var_boot > 0 else 0)
                
                alpha = 1 - self.confidence_level
                ST_conf[i] = np.percentile(ST_boot, 100 * (1 - alpha/2)) - \
                             np.percentile(ST_boot, 100 * alpha/2)
        
        return ST, ST_conf
    
    def _compute_second_order(self, Y_A: np.ndarray, Y_B: np.ndarray,
                              Y_AB: np.ndarray, Y_BA: np.ndarray
                              ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute second-order Sobol indices."""
        n_params = Y_AB.shape[0]
        N = len(Y_A)
        
        var_total = np.var(np.concatenate([Y_A, Y_B]), ddof=1)
        
        S2 = np.zeros((n_params, n_params))
        S2_conf = np.zeros((n_params, n_params))
        
        # First compute first-order indices
        S1 = np.zeros(n_params)
        for i in range(n_params):
            Vi = np.mean(Y_B * (Y_AB[i] - Y_A))
            S1[i] = Vi / var_total if var_total > 0 else 0
        
        # Second-order indices
        for i in range(n_params):
            for j in range(i + 1, n_params):
                Vij = np.mean(Y_BA[i] * Y_AB[j] - Y_A * Y_B)
                Sij = Vij / var_total - S1[i] - S1[j] if var_total > 0 else 0
                S2[i, j] = S2[j, i] = max(0, Sij)  # Clip negative values
        
        return S2, S2_conf
    
    @property
    def total_samples(self) -> int:
        """Total number of model evaluations required."""
        n_params = self.parameter_space.n_parameters
        if self.calc_second_order:
            return self.n_samples * (2 * n_params + 2)
        else:
            return self.n_samples * (n_params + 2)
