"""
Example: Sobol sensitivity analysis for SystemModel (only Sobol, no Morris)

This script:
- Varies a selected subset of model parameters
- Evaluates the real SystemModel
- Computes Sobol S1 and ST for the chosen outputs
- Saves basic bar plots

Assumes this file is inside: sensitivity_analysis/examples/
and your SystemModel is in DesignModel_120126_newLayout_V2.py
"""

import os
import sys
import numpy as np
import warnings

warnings.filterwarnings('ignore')

# -----------------------------------------------------------------------------
# PATH SETUP (so that "sensitivity_analysis" and your model can be imported)
# -----------------------------------------------------------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))

if os.path.basename(script_dir) == 'examples':
    package_dir = os.path.dirname(script_dir)   # .../sensitivity_analysis
    root_dir = os.path.dirname(package_dir)     # project root
else:
    root_dir = script_dir

if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from sensitivity_analysis import (
    Parameter,
    ParameterSpace,
    SensitivityAnalyzer,
    SensitivityPlotter,
)
from sensitivity_analysis.analysis.sensitivity_analyzer import OutputSpec

# Import your actual model
from DesignModel_120126_newLayout_V2 import SystemModel


# -----------------------------------------------------------------------------
# MODEL WRAPPER
# -----------------------------------------------------------------------------
def create_model_wrapper():
    """
    Wrapper for the real SystemModel that:
    - Takes a dict of inputs
    - Runs SystemModel.calculate()
    - Returns a dict of scalar outputs
    """

    def evaluate_model(inputs: dict) -> dict:
        import io

        # Suppress verbose printing from the model during batch runs
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            model = SystemModel(inputs=inputs)
            results, ua_values = model.calculate()
        except Exception as e:
            # Restore stdout before printing error
            sys.stdout = old_stdout
            print(f"Model run failed: {e}")
            # Return NaNs for all outputs so those samples are ignored
            return {
                'COP_sys': np.nan,
                'COP_HTHP': np.nan,
                'COP_steam': np.nan,
                'W_dot_tot': np.nan,
            }

        # Restore stdout
        sys.stdout = old_stdout

        # Extract outputs (adapt keys if needed)
        return {
            'COP_sys':   results.get('COP_sys',   np.nan),
            'COP_HTHP':  results.get('COP_HTHP',  np.nan),
            'COP_steam': results.get('COP_steam', np.nan),
            'W_dot_tot': results.get('W_dot_tot', np.nan),
        }

    return evaluate_model


# -----------------------------------------------------------------------------
# PARAMETER AND OUTPUT DEFINITIONS
# -----------------------------------------------------------------------------
def define_parameter_space() -> ParameterSpace:
    """
    Define only the parameters you want to vary in this Sobol run.
    Everything else will be fixed at nominal values.
    """

    params = [
        # Steam compressor isentropic efficiency
        Parameter(
            name='IE_W_CP_-',
            min_value=0.50,
            max_value=0.85,
            distribution='triangular',
            dist_params={'mode': 0.70},
            description='Steam compressor isentropic efficiency'
        ),

        # Steam compressor heat loss factor
        Parameter(
            name='HLF_W_CP_-',
            min_value=0.01,
            max_value=0.15,
            distribution='uniform',
            description='Steam compressor heat loss factor'
        ),

        # Bottom temperature
        Parameter(
            name='T_W_BOT_degC',
            min_value=120,
            max_value=140,
            distribution='uniform',
            description='Steam cycle bottom temperature'
        ),

        # Top temperature
        Parameter(
            name='T_W_TOP_degC',
            min_value=180,
            max_value=220,
            distribution='uniform',
            description='Steam cycle top temperature'
        ),
    ]

    return ParameterSpace(params)


def define_base_inputs() -> dict:
    """
    Fixed nominal values for all inputs that are NOT varied.
    Must be consistent with SystemModel.Input_Standardizer expectations.
    """

    return {
        # Steam side
        'HLF_W_CP_-': 0.05,
        'IE_W_CP_-': 0.70,
        'T_W_BOT_degC': 130,
        'T_W_TOP_degC': 200,
        'T_W_SC_degC': 80,

        # HTHP side
        'HLF_HC_TOP_CP_-': 0.05,
        'HLF_HC_BOT_CP_-': 0.05,
        'IE_HC_TOP_CP_-': 0.70,
        'IE_HC_BOT_CP_-': 0.70,
        'DT_PP_CD_K': 5,
        'DT_PP_IC_K': 10,
        'DT_PP_EVP_K': 3,
        'DT_PP_SRC_K': 10,
        'DT_PP_DRY_K': 15,
        'DT_HC_TOP_SGHX_K': 3,
        'DT_HC_BOT_SGHX_K': 3,
        'EHX_HC_TOP_IC_-': 0.8,
        'EHX_HC_BOT_IC_-': 0.8,
        'DT_HC_TOP_SC_K': 1e-3,
        'DT_HC_BOT_SC_K': 1e-3,

        # Dryer/material
        'MC_RAP_IN_DRY_-': 0.05,
        'T_RAP_IN_DRY_degC': 10,
        'T_RAP_OUT_DRY_degC': 150,
        'MF_RAP_IN_DRY_TonPh': 10,
        'CHP_RAP_IN_DRY_kJPkgK': 0.8,

        # Other
        'DT_W_PP_CD_K': 10,
        'Q_IN_ESRC_kW': 0,
        'epsilon_HR_HX': 15,
        'W_air_LTsteamSink_in': 0.03,
        'm_dot_frac_dryer': 0.08,
    }


def define_outputs():
    """
    Which outputs to analyze with Sobol.
    """

    return [
        OutputSpec(name='COP_sys',   description='System COP'),
        OutputSpec(name='W_dot_tot', description='Total power [kW]'),
        # You can add COP_steam, COP_HTHP, etc.
    ]


# -----------------------------------------------------------------------------
# MAIN: RUN ONLY SOBOL
# -----------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("SOBOL SENSITIVITY ANALYSIS - SystemModel (only Sobol)")
    print("=" * 70)

    # 1) Setup
    model_func   = create_model_wrapper()
    param_space  = define_parameter_space()
    base_inputs  = define_base_inputs()
    outputs      = define_outputs()

    print("\nParameters to analyze:")
    for p in param_space.parameters:
        print(f"  {p.name}: [{p.min_value}, {p.max_value}] ({p.distribution})")

    print("\nOutputs to analyze:")
    for o in outputs:
        print(f"  {o.name}")

    # 2) Create SensitivityAnalyzer
    analyzer = SensitivityAnalyzer(
        model_callable=model_func,
        parameter_space=param_space,
        outputs=outputs,
        base_inputs=base_inputs,
        n_workers=1,  # can increase if you want parallel runs and your model is safe for it
    )

    # 3) Run Sobol only
    #    n_samples is the base sample size N; total evaluations = N*(k+2)
    #    where k = number of parameters.
    sobol_results = analyzer.run_sobol(
        n_samples=256,           # increase for more accuracy (512–2048 typical)
        calc_second_order=False, # set True if you also want S2
        random_state=42
    )

    # 4) Ranking of most relevant parameters (Sobol)
    for out in outputs:
        res = sobol_results[out.name]

        ranking_s1 = res.get_rankings(metric='S1')
        print(f"\nSobol ranking for output '{out.name}' (by S1):")
        for i, (name, value) in enumerate(ranking_s1, 1):
            print(f"  {i}. {name:<25} S1 = {value:.4f}")

        ranking_st = res.get_rankings(metric='ST')
        print(f"\nSobol ranking for output '{out.name}' (by ST):")
        for i, (name, value) in enumerate(ranking_st, 1):
            print(f"  {i}. {name:<25} ST = {value:.4f}")

    # 5) Plots (Sobol bar plots for each output)
    plotter = SensitivityPlotter(figsize=(8, 6))
    out_dir = os.path.join(root_dir, "sobol_results")
    os.makedirs(out_dir, exist_ok=True)

    for out in outputs:
        res = sobol_results[out.name]
        fig = plotter.plot_sobol_bar(res, output_name=out.name)
        fname = os.path.join(out_dir, f"sobol_{out.name}.png")
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        print(f"Saved: {fname}")

    print("\nAnalysis complete.")


if __name__ == "__main__":
    main()
