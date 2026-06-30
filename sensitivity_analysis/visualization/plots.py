"""
Visualization utilities for sensitivity analysis results.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Tuple
from ..core.morris import MorrisResults
from ..core.sobol import SobolResults


class SensitivityPlotter:
    """
    Plotting utilities for sensitivity analysis results.
    """
    
    def __init__(self, figsize: Tuple[int, int] = (10, 6),
                 style: str = 'seaborn-v0_8-whitegrid'):
        """
        Initialize plotter.
        
        Args:
            figsize: Default figure size
            style: Matplotlib style
        """
        self.figsize = figsize
        try:
            plt.style.use(style)
        except:
            pass  # Ignore if style not available
    def plot_uncertainty_hist(
        self,
        values: np.ndarray,
        output_name: str = "",
        ax: Optional[plt.Axes] = None,
        bins: int = 30,
    ) -> plt.Figure:
        """
        Plot histogram of an output's Monte Carlo distribution.
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        else:
            fig = ax.figure

        ax.hist(values, bins=bins, color="steelblue", alpha=0.7, edgecolor="black")
        ax.set_xlabel(output_name or "Output")
        ax.set_ylabel("Frequency")
        ax.set_title(f"Monte Carlo Distribution{': ' + output_name if output_name else ''}")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return fig
    def plot_morris(self, results: MorrisResults,
                    output_name: str = "",
                    ax: Optional[plt.Axes] = None,
                    show_names: bool = True,
                    threshold_line: bool = True) -> plt.Figure:
        """
        Create Morris μ* vs σ scatter plot.
        
        Points in the upper right indicate parameters with strong
        nonlinear effects or interactions.
        
        Args:
            results: MorrisResults object
            output_name: Name for the plot title
            ax: Existing axes or None
            show_names: Whether to show parameter names
            threshold_line: Whether to show σ = μ* line
            
        Returns:
            Matplotlib figure
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        else:
            fig = ax.figure
        
        # Plot points
        scatter = ax.scatter(results.mu_star, results.sigma, 
                            s=100, alpha=0.7, c='steelblue', edgecolors='black')
        
        # Add parameter names
        if show_names:
            for i, name in enumerate(results.parameter_names):
                ax.annotate(name, (results.mu_star[i], results.sigma[i]),
                           xytext=(5, 5), textcoords='offset points',
                           fontsize=9, alpha=0.8)
        
        # Add threshold line (σ = μ*)
        if threshold_line:
            max_val = max(np.max(results.mu_star), np.max(results.sigma))
            ax.plot([0, max_val], [0, max_val], 'k--', alpha=0.3, 
                   label='σ = μ* (nonlinearity threshold)')
        
        ax.set_xlabel('μ* (Mean of Absolute Elementary Effects)', fontsize=11)
        ax.set_ylabel('σ (Standard Deviation of EE)', fontsize=11)
        ax.set_title(f'Morris Sensitivity Analysis{": " + output_name if output_name else ""}',
                    fontsize=12)
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_sobol_bar(self, results: SobolResults,
                       output_name: str = "",
                       ax: Optional[plt.Axes] = None,
                       show_confidence: bool = True,
                       sort_by: str = 'ST') -> plt.Figure:
        """
        Create bar chart of Sobol indices.
        
        Args:
            results: SobolResults object
            output_name: Name for the plot title
            ax: Existing axes or None
            show_confidence: Whether to show confidence intervals
            sort_by: Sort by 'S1', 'ST', or None
            
        Returns:
            Matplotlib figure
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        else:
            fig = ax.figure
        
        n_params = len(results.parameter_names)
        
        # Sort parameters
        if sort_by == 'ST':
            order = np.argsort(results.ST)[::-1]
        elif sort_by == 'S1':
            order = np.argsort(results.S1)[::-1]
        else:
            order = np.arange(n_params)
        
        names = [results.parameter_names[i] for i in order]
        s1 = results.S1[order]
        st = results.ST[order]
        
        x = np.arange(n_params)
        width = 0.35
        
        # Plot bars
        bars1 = ax.barh(x + width/2, s1, width, label='First-order (S1)', 
                       color='steelblue', alpha=0.8)
        bars2 = ax.barh(x - width/2, st, width, label='Total-order (ST)', 
                       color='coral', alpha=0.8)
        
        # Add confidence intervals
        if show_confidence:
            s1_conf = results.S1_conf[order]
            st_conf = results.ST_conf[order]
            ax.errorbar(s1, x + width/2, xerr=s1_conf/2, fmt='none', 
                       color='black', capsize=3, alpha=0.5)
            ax.errorbar(st, x - width/2, xerr=st_conf/2, fmt='none', 
                       color='black', capsize=3, alpha=0.5)
        
        ax.set_yticks(x)
        ax.set_yticklabels(names)
        ax.set_xlabel('Sensitivity Index', fontsize=11)
        ax.set_title(f'Sobol Sensitivity Indices{": " + output_name if output_name else ""}',
                    fontsize=12)
        ax.legend(loc='lower right')
        ax.set_xlim(left=0)
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        return fig
    
    def plot_sobol_pie(self, results: SobolResults,
                       output_name: str = "",
                       use_total: bool = True,
                       min_percentage: float = 2.0) -> plt.Figure:
        """
        Create pie chart of Sobol indices.
        
        Args:
            results: SobolResults object
            output_name: Name for the plot title
            use_total: Use total-order (True) or first-order (False)
            min_percentage: Minimum percentage to show label
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        values = results.ST if use_total else results.S1
        values = np.maximum(values, 0)  # Ensure non-negative
        total = values.sum()
        
        if total > 0:
            # Normalize to percentages
            percentages = values / total * 100
            
            # Separate small slices
            labels = []
            for name, pct in zip(results.parameter_names, percentages):
                if pct >= min_percentage:
                    labels.append(f'{name}\n({pct:.1f}%)')
                else:
                    labels.append('')
            
            # Colors
            colors = plt.cm.tab20(np.linspace(0, 1, len(values)))
            
            wedges, texts, autotexts = ax.pie(
                values, labels=labels, autopct=lambda p: f'{p:.1f}%' if p >= min_percentage else '',
                colors=colors, startangle=90, pctdistance=0.75
            )
            
            # Make labels readable
            plt.setp(autotexts, size=8)
            plt.setp(texts, size=9)
        
        index_type = "Total-order (ST)" if use_total else "First-order (S1)"
        ax.set_title(f'Sobol {index_type} Indices{": " + output_name if output_name else ""}',
                    fontsize=12)
        
        plt.tight_layout()
        return fig
    
    def plot_comparison(self, 
                        morris_results: Dict[str, MorrisResults],
                        sobol_results: Dict[str, SobolResults],
                        output_names: Optional[List[str]] = None) -> plt.Figure:
        """
        Create comparison plot of Morris and Sobol results.
        
        Args:
            morris_results: Dictionary of Morris results
            sobol_results: Dictionary of Sobol results
            output_names: Specific outputs to plot
            
        Returns:
            Matplotlib figure
        """
        if output_names is None:
            output_names = list(set(morris_results.keys()) & set(sobol_results.keys()))
        
        n_outputs = len(output_names)
        fig, axes = plt.subplots(n_outputs, 2, figsize=(14, 5*n_outputs))
        
        if n_outputs == 1:
            axes = axes.reshape(1, -1)
        
        for i, out_name in enumerate(output_names):
            if out_name in morris_results:
                self.plot_morris(morris_results[out_name], out_name, ax=axes[i, 0])
            if out_name in sobol_results:
                self.plot_sobol_bar(sobol_results[out_name], out_name, ax=axes[i, 1])
        
        plt.tight_layout()
        return fig
    
    def plot_rankings(self,
                      morris_results: Optional[MorrisResults] = None,
                      sobol_results: Optional[SobolResults] = None,
                      output_name: str = "",
                      top_n: int = 10) -> plt.Figure:
        """
        Create parameter ranking comparison plot.
        
        Args:
            morris_results: Optional Morris results
            sobol_results: Optional Sobol results  
            output_name: Name for the plot title
            top_n: Number of top parameters to show
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(top_n)
        width = 0.35
        
        if morris_results is not None:
            # Normalize Morris μ*
            mu_star_norm = morris_results.mu_star / np.max(morris_results.mu_star)
            order = np.argsort(mu_star_norm)[::-1][:top_n]
            names_morris = [morris_results.parameter_names[i] for i in order]
            values_morris = mu_star_norm[order]
            ax.barh(x + width/2, values_morris, width, label='Morris μ* (normalized)',
                   color='steelblue', alpha=0.8)
        
        if sobol_results is not None:
            order = np.argsort(sobol_results.ST)[::-1][:top_n]
            names_sobol = [sobol_results.parameter_names[i] for i in order]
            values_sobol = sobol_results.ST[order]
            ax.barh(x - width/2, values_sobol, width, label='Sobol ST',
                   color='coral', alpha=0.8)
        
        # Use parameter names from available results
        if sobol_results is not None:
            ax.set_yticks(x)
            ax.set_yticklabels(names_sobol)
        elif morris_results is not None:
            ax.set_yticks(x)
            ax.set_yticklabels(names_morris)
        
        ax.set_xlabel('Sensitivity Index (normalized)', fontsize=11)
        ax.set_title(f'Parameter Importance Rankings{": " + output_name if output_name else ""}',
                    fontsize=12)
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        return fig
    
    def save_all_plots(self, 
                       morris_results: Dict[str, MorrisResults],
                       sobol_results: Dict[str, SobolResults],
                       output_dir: str = "sensitivity_plots",
                       format: str = 'png',
                       dpi: int = 150) -> None:
        """
        Save all plots to files.
        
        Args:
            morris_results: Dictionary of Morris results
            sobol_results: Dictionary of Sobol results
            output_dir: Output directory
            format: Image format
            dpi: Image resolution
        """
        from pathlib import Path
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        for out_name in morris_results:
            fig = self.plot_morris(morris_results[out_name], out_name)
            fig.savefig(f"{output_dir}/morris_{out_name}.{format}", dpi=dpi)
            plt.close(fig)
        
        for out_name in sobol_results:
            fig = self.plot_sobol_bar(sobol_results[out_name], out_name)
            fig.savefig(f"{output_dir}/sobol_bar_{out_name}.{format}", dpi=dpi)
            plt.close(fig)
            
            fig = self.plot_sobol_pie(sobol_results[out_name], out_name)
            fig.savefig(f"{output_dir}/sobol_pie_{out_name}.{format}", dpi=dpi)
            plt.close(fig)
        
        # Comparison plot
        common_outputs = set(morris_results.keys()) & set(sobol_results.keys())
        if common_outputs:
            fig = self.plot_comparison(morris_results, sobol_results, 
                                       list(common_outputs))
            fig.savefig(f"{output_dir}/comparison.{format}", dpi=dpi)
            plt.close(fig)
