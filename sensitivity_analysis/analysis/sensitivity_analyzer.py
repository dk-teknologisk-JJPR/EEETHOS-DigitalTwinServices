"""
Main sensitivity analysis orchestrator.
"""

import numpy as np
from typing import Callable, Dict, List, Optional, Any, Union
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor, as_completed
import warnings
from tqdm import tqdm

from ..core.parameter import ParameterSpace, Parameter
from ..core.morris import MorrisAnalyzer, MorrisResults
from ..core.sobol import SobolAnalyzer, SobolResults


@dataclass
class OutputSpec:
    """Specification for a model output to analyze."""
    name: str
    extractor: Optional[Callable[[Any], float]] = None
    description: str = ""
    
    def extract(self, model_result: Any) -> float:
        """Extract the output value from model result."""
        if self.extractor is not None:
            return self.extractor(model_result)
        elif isinstance(model_result, dict):
            return model_result[self.name]
        elif isinstance(model_result, (int, float)):
            return float(model_result)
        else:
            raise ValueError(f"Cannot extract output '{self.name}' from model result")


class SensitivityAnalyzer:
    """
    Main class for performing global sensitivity analysis.
    
    Supports Morris Method (screening) and Sobol Indices (variance-based).
    """
    
    def __init__(self, 
                 model_callable: Callable,
                 parameter_space: ParameterSpace,
                 outputs: List[Union[str, OutputSpec]],
                 base_inputs: Optional[Dict[str, Any]] = None,
                 n_workers: int = 1):
        """
        Initialize sensitivity analyzer.
        
        Args:
            model_callable: Function that takes a dict of parameters and returns outputs
            parameter_space: ParameterSpace defining parameters to vary
            outputs: List of output names or OutputSpec objects to analyze
            base_inputs: Base input dictionary (parameters not being varied)
            n_workers: Number of parallel workers for model evaluation
        """
        self.model_callable = model_callable
        self.parameter_space = parameter_space
        self.base_inputs = base_inputs or {}
        self.n_workers = n_workers
        
        # Process outputs
        self.outputs: List[OutputSpec] = []
        for out in outputs:
            if isinstance(out, str):
                self.outputs.append(OutputSpec(name=out))
            else:
                self.outputs.append(out)
        
        self._morris_results: Optional[Dict[str, MorrisResults]] = None
        self._sobol_results: Optional[Dict[str, SobolResults]] = None
    
    def _evaluate_model(self, param_dict: Dict[str, float]) -> Dict[str, float]:
        """Evaluate model with given parameters."""
        # Merge with base inputs
        full_inputs = {**self.base_inputs, **param_dict}
        
        try:
            result = self.model_callable(full_inputs)
            
            # Extract outputs
            output_values = {}
            for out_spec in self.outputs:
                try:
                    output_values[out_spec.name] = out_spec.extract(result)
                except Exception as e:
                    warnings.warn(f"Failed to extract output '{out_spec.name}': {e}")
                    output_values[out_spec.name] = np.nan
            
            return output_values
            
        except Exception as e:
            warnings.warn(f"Model evaluation failed: {e}")
            return {out.name: np.nan for out in self.outputs}
    
    def _evaluate_samples(self, sample_dicts: List[Dict[str, float]], 
                          desc: str = "Evaluating model") -> np.ndarray:
        """Evaluate model for all samples."""
        n_samples = len(sample_dicts)
        n_outputs = len(self.outputs)
        results = np.zeros((n_samples, n_outputs))
        
        if self.n_workers == 1:
            # Sequential evaluation
            for i, params in enumerate(tqdm(sample_dicts, desc=desc)):
                output_dict = self._evaluate_model(params)
                for j, out_spec in enumerate(self.outputs):
                    results[i, j] = output_dict[out_spec.name]
        else:
            # Parallel evaluation
            with ProcessPoolExecutor(max_workers=self.n_workers) as executor:
                futures = {
                    executor.submit(self._evaluate_model, params): i 
                    for i, params in enumerate(sample_dicts)
                }
                
                for future in tqdm(as_completed(futures), total=n_samples, desc=desc):
                    i = futures[future]
                    try:
                        output_dict = future.result()
                        for j, out_spec in enumerate(self.outputs):
                            results[i, j] = output_dict[out_spec.name]
                    except Exception as e:
                        warnings.warn(f"Sample {i} failed: {e}")
                        results[i, :] = np.nan
        
        return results
    
    def run_morris(self, n_trajectories: int = 10, n_levels: int = 4,
                   random_state: Optional[int] = None) -> Dict[str, MorrisResults]:
        """
        Run Morris Method sensitivity analysis.
        
        Args:
            n_trajectories: Number of trajectories (r), typically 10-50
            n_levels: Number of grid levels (p), typically 4-10
            random_state: Random seed for reproducibility
            
        Returns:
            Dictionary mapping output names to MorrisResults
        """
        print(f"\n{'='*60}")
        print("MORRIS METHOD SENSITIVITY ANALYSIS")
        print(f"{'='*60}")
        print(f"Parameters: {self.parameter_space.names}")
        print(f"Outputs: {[o.name for o in self.outputs]}")
        print(f"Trajectories: {n_trajectories}, Levels: {n_levels}")
        
        analyzer = MorrisAnalyzer(
            parameter_space=self.parameter_space,
            n_trajectories=n_trajectories,
            n_levels=n_levels,
            random_state=random_state
        )
        
        print(f"Total model evaluations: {analyzer.n_samples}")
        print(f"{'='*60}\n")
        
        # Get samples and evaluate
        _, sample_dicts = analyzer.get_sample_points()
        outputs = self._evaluate_samples(sample_dicts, desc="Morris sampling")
        
        # Analyze each output
        self._morris_results = {}
        for j, out_spec in enumerate(self.outputs):
            valid_mask = ~np.isnan(outputs[:, j])
            if valid_mask.sum() < analyzer.n_samples * 0.5:
                warnings.warn(f"More than 50% of samples failed for output '{out_spec.name}'")
            
            # Create temporary analyzer with valid samples
            result = analyzer.analyze(outputs[:, j])
            self._morris_results[out_spec.name] = result
            
            print(f"\n{'-'*40}")
            print(f"Morris Results for '{out_spec.name}':")
            print(f"{'-'*40}")
            print(f"{'Parameter':<25} {'μ*':<12} {'σ':<12}")
            print(f"{'-'*40}")
            for name, mu_star, sigma in zip(result.parameter_names, 
                                            result.mu_star, result.sigma):
                print(f"{name:<25} {mu_star:<12.4f} {sigma:<12.4f}")
        
        return self._morris_results
    
    def run_sobol(self, n_samples: int = 1024, 
                  calc_second_order: bool = False,
                  random_state: Optional[int] = None) -> Dict[str, SobolResults]:
        """
        Run Sobol Indices sensitivity analysis.
        
        Args:
            n_samples: Base sample size (N), preferably power of 2
            calc_second_order: Whether to compute second-order indices
            random_state: Random seed for reproducibility
            
        Returns:
            Dictionary mapping output names to SobolResults
        """
        print(f"\n{'='*60}")
        print("SOBOL INDICES SENSITIVITY ANALYSIS")
        print(f"{'='*60}")
        print(f"Parameters: {self.parameter_space.names}")
        print(f"Outputs: {[o.name for o in self.outputs]}")
        print(f"Base samples: {n_samples}")
        print(f"Second-order: {calc_second_order}")
        
        analyzer = SobolAnalyzer(
            parameter_space=self.parameter_space,
            n_samples=n_samples,
            calc_second_order=calc_second_order,
            random_state=random_state
        )
        
        print(f"Total model evaluations: {analyzer.total_samples}")
        print(f"{'='*60}\n")
        
        # Get samples and evaluate
        _, sample_dicts = analyzer.get_sample_points()
        outputs = self._evaluate_samples(sample_dicts, desc="Sobol sampling")
        
        # Analyze each output
        self._sobol_results = {}
        for j, out_spec in enumerate(self.outputs):
            valid_mask = ~np.isnan(outputs[:, j])
            if valid_mask.sum() < analyzer.total_samples * 0.5:
                warnings.warn(f"More than 50% of samples failed for output '{out_spec.name}'")
            
            result = analyzer.analyze(outputs[:, j])
            self._sobol_results[out_spec.name] = result
            
            print(f"\n{'-'*40}")
            print(f"Sobol Results for '{out_spec.name}':")
            print(f"{'-'*40}")
            print(f"{'Parameter':<25} {'S1':<12} {'ST':<12} {'Interaction':<12}")
            print(f"{'-'*40}")
            interactions = result.get_interaction_strength()
            for name, s1, st in zip(result.parameter_names, result.S1, result.ST):
                print(f"{name:<25} {s1:<12.4f} {st:<12.4f} {st-s1:<12.4f}")
        
        return self._sobol_results
    
    def run_full_analysis(self, 
                          morris_trajectories: int = 10,
                          morris_levels: int = 4,
                          sobol_samples: int = 1024,
                          sobol_second_order: bool = False,
                          random_state: Optional[int] = None
                          ) -> Dict[str, Dict[str, Any]]:
        """
        Run both Morris and Sobol analyses.
        
        Args:
            morris_trajectories: Number of Morris trajectories
            morris_levels: Number of Morris levels
            sobol_samples: Number of Sobol base samples
            sobol_second_order: Whether to compute second-order Sobol indices
            random_state: Random seed
            
        Returns:
            Dictionary with 'morris' and 'sobol' results
        """
        morris_results = self.run_morris(
            n_trajectories = morris_trajectories,
            n_levels = morris_levels,
            random_state = random_state
        )
        
        sobol_results = self.run_sobol(
            n_samples=sobol_samples,
            calc_second_order=sobol_second_order,
            random_state=random_state
        )
        
        return {
            'morris': morris_results,
            'sobol': sobol_results
        }
    
    def get_influential_parameters(self, 
                                   output_name: str,
                                   method: str = 'sobol',
                                   threshold: float = 0.05) -> List[str]:
        """
        Get list of influential parameters for an output.
        
        Args:
            output_name: Name of the output
            method: 'morris' or 'sobol'
            threshold: Minimum sensitivity value to be considered influential
            
        Returns:
            List of influential parameter names
        """
        if method == 'morris':
            if self._morris_results is None:
                raise RuntimeError("Run Morris analysis first")
            results = self._morris_results[output_name]
            # Normalize mu_star
            max_mu_star = np.max(results.mu_star)
            if max_mu_star > 0:
                normalized = results.mu_star / max_mu_star
                return [name for name, val in zip(results.parameter_names, normalized) 
                        if val >= threshold]
            return []
            
        elif method == 'sobol':
            if self._sobol_results is None:
                raise RuntimeError("Run Sobol analysis first")
            results = self._sobol_results[output_name]
            return [name for name, val in zip(results.parameter_names, results.ST) 
                    if val >= threshold]
        else:
            raise ValueError(f"Unknown method: {method}")
