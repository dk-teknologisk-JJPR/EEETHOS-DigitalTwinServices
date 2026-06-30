"""
Sampling strategies for sensitivity analysis.
"""

import numpy as np
from typing import Optional, Tuple
from scipy.stats import qmc


class Sampler:
    """
    Sampling methods for sensitivity analysis.
    """
    
    @staticmethod
    def latin_hypercube(n_samples: int, n_dimensions: int, 
                        random_state: Optional[int] = None) -> np.ndarray:
        """
        Generate Latin Hypercube samples in [0, 1]^d.
        
        Args:
            n_samples: Number of samples
            n_dimensions: Number of dimensions
            random_state: Random seed
            
        Returns:
            Array of shape (n_samples, n_dimensions)
        """
        sampler = qmc.LatinHypercube(d=n_dimensions, seed=random_state)
        return sampler.random(n=n_samples)
    
    @staticmethod
    def sobol_sequence(n_samples: int, n_dimensions: int,
                       random_state: Optional[int] = None) -> np.ndarray:
        """
        Generate Sobol quasi-random sequence in [0, 1]^d.
        
        Args:
            n_samples: Number of samples (should be power of 2)
            n_dimensions: Number of dimensions
            random_state: Random seed for scrambling
            
        Returns:
            Array of shape (n_samples, n_dimensions)
        """
        sampler = qmc.Sobol(d=n_dimensions, scramble=True, seed=random_state)
        return sampler.random(n=n_samples)
    
    @staticmethod
    def morris_trajectories(n_trajectories: int, n_dimensions: int,
                           n_levels: int = 4, 
                           random_state: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate Morris method trajectories.
        
        Each trajectory consists of (n_dimensions + 1) points, where each
        successive point differs from the previous by a step in one dimension.
        
        Args:
            n_trajectories: Number of trajectories (r)
            n_dimensions: Number of parameters (k)
            n_levels: Number of levels in the grid (p)
            random_state: Random seed
            
        Returns:
            samples: Array of shape (n_trajectories * (n_dimensions + 1), n_dimensions)
            trajectory_indices: Array indicating which trajectory each sample belongs to
        """
        if random_state is not None:
            np.random.seed(random_state)
        
        # Step size (delta)
        delta = n_levels / (2 * (n_levels - 1))
        
        all_samples = []
        trajectory_indices = []
        
        for t in range(n_trajectories):
            # Random base point from grid
            base = np.random.choice(
                np.linspace(0, 1 - delta, n_levels // 2 + 1), 
                size=n_dimensions
            )
            
            # Random permutation of dimensions
            perm = np.random.permutation(n_dimensions)
            
            # Build trajectory
            trajectory = np.zeros((n_dimensions + 1, n_dimensions))
            trajectory[0] = base
            
            for i, dim in enumerate(perm):
                trajectory[i + 1] = trajectory[i].copy()
                # Random direction (+/- delta)
                if np.random.random() > 0.5:
                    trajectory[i + 1, dim] = min(1, trajectory[i, dim] + delta)
                else:
                    trajectory[i + 1, dim] = max(0, trajectory[i, dim] - delta)
            
            all_samples.append(trajectory)
            trajectory_indices.extend([t] * (n_dimensions + 1))
        
        return np.vstack(all_samples), np.array(trajectory_indices)
    
    @staticmethod
    def saltelli_sample(n_samples: int, n_dimensions: int,
                        random_state: Optional[int] = None,
                        calc_second_order: bool = True) -> np.ndarray:
        """
        Generate Saltelli sampling matrix for Sobol indices.
        
        Creates matrices A, B, and AB_i for computing first-order,
        total-order, and optionally second-order Sobol indices.
        
        Args:
            n_samples: Base sample size (N)
            n_dimensions: Number of parameters (k)
            random_state: Random seed
            calc_second_order: Whether to include samples for second-order indices
            
        Returns:
            Array of shape (N * (2k + 2), k) if calc_second_order,
            otherwise (N * (k + 2), k)
        """
        if random_state is not None:
            np.random.seed(random_state)
        
        # Generate base matrices A and B using Sobol sequence
        sampler = qmc.Sobol(d=2 * n_dimensions, scramble=True, seed=random_state)
        base = sampler.random(n=n_samples)
        
        A = base[:, :n_dimensions]
        B = base[:, n_dimensions:]
        
        samples = [A, B]
        
        # Create AB matrices (A with i-th column from B)
        for i in range(n_dimensions):
            AB_i = A.copy()
            AB_i[:, i] = B[:, i]
            samples.append(AB_i)
        
        # Create BA matrices for second-order indices
        if calc_second_order:
            for i in range(n_dimensions):
                BA_i = B.copy()
                BA_i[:, i] = A[:, i]
                samples.append(BA_i)
        
        return np.vstack(samples)
