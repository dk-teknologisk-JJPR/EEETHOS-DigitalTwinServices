"""
Results handling and export utilities.
"""

import json
import numpy as np
from typing import Dict, Any, Optional
from pathlib import Path
import pandas as pd

from ..core.morris import MorrisResults
from ..core.sobol import SobolResults


class SensitivityResults:
    """
    Container for sensitivity analysis results with export capabilities.
    """
    
    def __init__(self, 
                 morris_results: Optional[Dict[str, MorrisResults]] = None,
                 sobol_results: Optional[Dict[str, SobolResults]] = None):
        self.morris = morris_results or {}
        self.sobol = sobol_results or {}
    
    def to_dataframe(self, method: str = 'sobol', 
                     output_name: Optional[str] = None) -> pd.DataFrame:
        """
        Convert results to pandas DataFrame.
        
        Args:
            method: 'morris' or 'sobol'
            output_name: Specific output name, or None for all outputs
            
        Returns:
            DataFrame with sensitivity indices
        """
        if method == 'morris':
            results_dict = self.morris
        else:
            results_dict = self.sobol
        
        if output_name:
            results_dict = {output_name: results_dict[output_name]}
        
        dfs = []
        for out_name, results in results_dict.items():
            if method == 'morris':
                df = pd.DataFrame({
                    'output': out_name,
                    'parameter': results.parameter_names,
                    'mu': results.mu,
                    'mu_star': results.mu_star,
                    'sigma': results.sigma
                })
            else:
                df = pd.DataFrame({
                    'output': out_name,
                    'parameter': results.parameter_names,
                    'S1': results.S1,
                    'S1_conf': results.S1_conf,
                    'ST': results.ST,
                    'ST_conf': results.ST_conf
                })
            dfs.append(df)
        
        return pd.concat(dfs, ignore_index=True)
    
    def to_json(self, filepath: str) -> None:
        """Export results to JSON file."""
        data = {
            'morris': {k: v.to_dict() for k, v in self.morris.items()},
            'sobol': {k: v.to_dict() for k, v in self.sobol.items()}
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    def to_csv(self, filepath: str, method: str = 'sobol') -> None:
        """Export results to CSV file."""
        df = self.to_dataframe(method=method)
        df.to_csv(filepath, index=False)
    
    def summary(self) -> str:
        """Generate text summary of results."""
        lines = []
        lines.append("=" * 60)
        lines.append("SENSITIVITY ANALYSIS SUMMARY")
        lines.append("=" * 60)
        
        if self.morris:
            lines.append("\nMORRIS METHOD RESULTS:")
            lines.append("-" * 40)
            for out_name, results in self.morris.items():
                lines.append(f"\n  Output: {out_name}")
                rankings = results.get_rankings('mu_star')[:5]
                for rank, (name, value) in enumerate(rankings, 1):
                    lines.append(f"    {rank}. {name}: μ* = {value:.4f}")
        
        if self.sobol:
            lines.append("\nSOBOL INDICES RESULTS:")
            lines.append("-" * 40)
            for out_name, results in self.sobol.items():
                lines.append(f"\n  Output: {out_name}")
                rankings = results.get_rankings('ST')[:5]
                for rank, (name, value) in enumerate(rankings, 1):
                    lines.append(f"    {rank}. {name}: ST = {value:.4f}")
        
        return "\n".join(lines)
