"""
Monte Carlo Uncertainty Analysis

This module provides tools to:
- Sample uncertain input parameters from their probability distributions
- Run the model for all samples
- Compute basic statistics and empirical distributions of outputs
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Any

import numpy as np
from tqdm import tqdm

from ..core.parameter import ParameterSpace
from .sensitivity_analyzer import SensitivityAnalyzer, OutputSpec


@dataclass
class UncertaintyResults:
    """
    Results of Monte Carlo uncertainty analysis for multiple outputs.

    Attributes:
        samples: Array of sampled parameter values (N x k)
        outputs: Dict: output_name -> array of model outputs (N,)
        stats:   Dict: output_name -> dict of summary statistics
                 (mean, std, p05, p50, p95, min, max)
    """
    samples: np.ndarray
    outputs: Dict[str, np.ndarray]
    stats: Dict[str, Dict[str, float]]

    def summary(self) -> str:
        """Text summary of statistics per output."""
        lines = []
        lines.append("=" * 60)
        lines.append("UNCERTAINTY ANALYSIS SUMMARY (Monte Carlo)")
        lines.append("=" * 60)

        for out_name, s in self.stats.items():
            lines.append(f"\nOutput: {out_name}")
            lines.append(f"  mean : {s['mean']:.4g}")
            lines.append(f"  std  : {s['std']:.4g}")
            lines.append(f"  p05  : {s['p05']:.4g}")
            lines.append(f"  p50  : {s['p50']:.4g}")
            lines.append(f"  p95  : {s['p95']:.4g}")
            lines.append(f"  min  : {s['min']:.4g}")
            lines.append(f"  max  : {s['max']:.4g}")

        return "\n".join(lines)


class UncertaintyAnalyzer:
    """
    Monte Carlo uncertainty analyzer.

    Uses the same model_callable, ParameterSpace, and outputs as SensitivityAnalyzer,
    but does *not* compute sensitivity indices. It only propagates input
    uncertainty into output uncertainty.

    Workflow:
    - Randomly sample inputs using ParameterSpace distributions
    - Evaluate the model
    - Compute empirical distributions & summary stats
    """

    def __init__(
        self,
        model_callable,
        parameter_space: ParameterSpace,
        outputs: List[OutputSpec],
        base_inputs: Optional[Dict[str, Any]] = None,
        n_workers: int = 1,
    ):
        """
        Initialize the Monte Carlo analyzer.

        Args:
            model_callable: function(inputs_dict) -> dict_of_outputs
            parameter_space: ParameterSpace object with parameters & distributions
            outputs: list of OutputSpec or output names
            base_inputs: dict of fixed inputs (not sampled)
            n_workers: currently only used for compatibility; we reuse
                       SensitivityAnalyzer's sequential evaluation
        """
        # Internally reuse SensitivityAnalyzer's evaluation logic
        self._sensitivity_analyzer = SensitivityAnalyzer(
            model_callable=model_callable,
            parameter_space=parameter_space,
            outputs=outputs,
            base_inputs=base_inputs,
            n_workers=1,  # keep sequential, Monte Carlo is simple to parallelize later
        )
        self.parameter_space = parameter_space
        self.outputs = self._sensitivity_analyzer.outputs

    def run(
        self,
        n_samples: int = 1000,
        random_state: Optional[int] = None
    ) -> UncertaintyResults:
        """
        Run Monte Carlo uncertainty analysis.

        Args:
            n_samples: number of Monte Carlo samples
            random_state: random seed for reproducibility

        Returns:
            UncertaintyResults with sampled inputs, raw outputs, and stats
        """
        if random_state is not None:
            np.random.seed(random_state)

        print(f"\n{'='*60}")
        print("MONTE CARLO UNCERTAINTY ANALYSIS")
        print(f"{'='*60}")
        print(f"Parameters: {self.parameter_space.names}")
        print(f"Outputs: {[o.name for o in self.outputs]}")
        print(f"Samples: {n_samples}")
        print(f"{'='*60}\n")

        # 1) Sample input parameters from their distributions
        samples = np.zeros((n_samples, self.parameter_space.n_parameters))
        for j, p in enumerate(self.parameter_space.parameters):
            samples[:, j] = p.sample(n_samples)

        sample_dicts = self.parameter_space.samples_to_dict(samples)

        # 2) Evaluate model for all samples
        outputs_array = self._sensitivity_analyzer._evaluate_samples(
            sample_dicts, desc="Monte Carlo runs"
        )

        # 3) Organize outputs
        outputs_dict: Dict[str, np.ndarray] = {}
        stats_dict: Dict[str, Dict[str, float]] = {}

        for j, out_spec in enumerate(self.outputs):
            y = outputs_array[:, j]
            # Remove NaNs if model failed for some samples
            y_valid = y[~np.isnan(y)]
            if len(y_valid) == 0:
                # No valid samples; fill with NaN stats
                stats = {k: np.nan for k in ["mean", "std", "p05", "p50", "p95", "min", "max"]}
                outputs_dict[out_spec.name] = y
                stats_dict[out_spec.name] = stats
                continue

            outputs_dict[out_spec.name] = y_valid

            stats = {
                "mean": float(np.mean(y_valid)),
                "std": float(np.std(y_valid, ddof=1)),
                "p05": float(np.percentile(y_valid, 5)),
                "p50": float(np.percentile(y_valid, 50)),
                "p95": float(np.percentile(y_valid, 95)),
                "min": float(np.min(y_valid)),
                "max": float(np.max(y_valid)),
            }
            stats_dict[out_spec.name] = stats

        return UncertaintyResults(samples=samples, outputs=outputs_dict, stats=stats_dict)
