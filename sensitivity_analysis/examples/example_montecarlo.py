"""
Example: Monte Carlo uncertainty analysis for SystemModel

This script:
- Varies a selected subset of model parameters (with distributions)
- Evaluates the real SystemModel many times
- Computes mean/std/percentiles of outputs
- Saves histograms of the outputs

Assumes this file is inside: sensitivity_analysis/examples/
and your SystemModel is in DesignModel_120126_newLayout_V2.py
"""

import os
import sys
import numpy as np
import warnings

warnings.filterwarnings('ignore')

# -----------------------------------------------------------------------------
# PATH SETUP
# -----------------------------------------------------------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))

if os.path.basename(script_dir) == "examples":
    package_dir = os.path.dirname(script_dir)   # .../sensitivity_analysis
    root_dir = os.path.dirname(package_dir)     # project root
else:
    root_dir = script_dir

if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from sensitivity_analysis import (
    Parameter,
    ParameterSpace,
    SensitivityPlotter,
)
from sensitivity_analysis.analysis.sensitivity_analyzer import OutputSpec
from sensitivity_analysis.analysis.uncertainty_analyzer import (
    UncertaintyAnalyzer,
)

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

        # Suppress verbose console output
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            model = SystemModel(inputs=inputs)
            results, ua_values = model.calculate()
        except Exception as e:
            sys.stdout = old_stdout
            print(f"Model run failed: {e}")
            # Return NaNs so that sample is effectively discarded
            return {
                "COP_sys": np.nan,
                "COP_HTHP": np.nan,
                "COP_steam": np.nan,
                "W_dot_tot": np.nan,
            }

        sys.stdout = old_stdout

        return {
            "COP_sys": results.get("COP_sys", np.nan),
            "COP_HTHP": results.get("COP_HTHP", np.nan),
            "COP_steam": results.get("COP_steam", np.nan),
            "W_dot_tot": results.get("W_dot_tot", np.nan),
        }

    return evaluate_model


# -----------------------------------------------------------------------------
# PARAMETER AND OUTPUT DEFINITIONS
# -----------------------------------------------------------------------------
def define_parameter_space() -> ParameterSpace:
    """
    Define uncertain parameters for Monte Carlo analysis.

    You can use the same distributions as in sensitivity analysis, or more
    realistic ones if you have statistical information.
    """

    params = [
        # Example: isentropic efficiency with a triangular distribution
        Parameter(
            name="IE_W_CP_-",
            min_value=0.50,
            max_value=0.85,
            distribution="triangular",
            dist_params={"mode": 0.70},
            description="Steam compressor isentropic efficiency",
        ),

        # Heat loss factor: assume uniform
        Parameter(
            name="HLF_W_CP_-",
            min_value=0.01,
            max_value=0.15,
            distribution="uniform",
            description="Steam compressor heat loss factor",
        ),

        # Bottom temperature: uniform
        Parameter(
            name="T_W_BOT_degC",
            min_value=120,
            max_value=140,
            distribution="uniform",
            description="Steam cycle bottom temperature",
        ),

        # Top temperature: uniform
        Parameter(
            name="T_W_TOP_degC",
            min_value=180,
            max_value=220,
            distribution="uniform",
            description="Steam cycle top temperature",
        ),

        # Example dryer moisture content: uniform
        Parameter(
            name="MC_RAP_IN_DRY_-",
            min_value=0.02,
            max_value=0.10,
            distribution="uniform",
            description="Material inlet moisture content",
        ),
    ]

    return ParameterSpace(params)


def define_base_inputs() -> dict:
    """
    Fixed nominal inputs (not varied in Monte Carlo).
    These should match what SystemModel.Input_Standardizer expects.
    """

    return {
        # Steam side
        "HLF_W_CP_-": 0.05,
        "IE_W_CP_-": 0.70,
        "T_W_BOT_degC": 130,
        "T_W_TOP_degC": 200,
        "T_W_SC_degC": 80,

        # HTHP side
        "HLF_HC_TOP_CP_-": 0.05,
        "HLF_HC_BOT_CP_-": 0.05,
        "IE_HC_TOP_CP_-": 0.70,
        "IE_HC_BOT_CP_-": 0.70,
        "DT_PP_CD_K": 5,
        "DT_PP_IC_K": 10,
        "DT_PP_EVP_K": 3,
        "DT_PP_SRC_K": 10,
        "DT_PP_DRY_K": 15,
        "DT_HC_TOP_SGHX_K": 3,
        "DT_HC_BOT_SGHX_K": 3,
        "EHX_HC_TOP_IC_-": 0.8,
        "EHX_HC_BOT_IC_-": 0.8,
        "DT_HC_TOP_SC_K": 1e-3,
        "DT_HC_BOT_SC_K": 1e-3,

        # Dryer/material
        "MC_RAP_IN_DRY_-": 0.05,  # this is *overwritten* by sampling
        "T_RAP_IN_DRY_degC": 10,
        "T_RAP_OUT_DRY_degC": 150,
        "MF_RAP_IN_DRY_TonPh": 10,
        "CHP_RAP_IN_DRY_kJPkgK": 0.8,

        # Other
        "DT_W_PP_CD_K": 10,
        "Q_IN_ESRC_kW": 0,
        "epsilon_HR_HX": 15,
        "W_air_LTsteamSink_in": 0.03,
        "m_dot_frac_dryer": 0.08,
    }


def define_outputs():
    """
    Outputs for which we want uncertainty distributions.
    """

    return [
        OutputSpec(name="COP_sys", description="System COP"),
        OutputSpec(name="W_dot_tot", description="Total power [kW]"),
        # Add more if you like, e.g. COP_steam, COP_HTHP
    ]


# -----------------------------------------------------------------------------
# MAIN: RUN MONTE CARLO
# -----------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("MONTE CARLO UNCERTAINTY ANALYSIS - SystemModel")
    print("=" * 70)

    # Setup
    model_func = create_model_wrapper()
    param_space = define_parameter_space()
    base_inputs = define_base_inputs()
    outputs_spec = define_outputs()

    print("\nUncertain parameters:")
    for p in param_space.parameters:
        print(f"  {p.name}: [{p.min_value}, {p.max_value}] (dist={p.distribution})")

    print("\nOutputs:")
    for o in outputs_spec:
        print(f"  {o.name}")

    # Create Monte Carlo analyzer
    mc_analyzer = UncertaintyAnalyzer(
        model_callable=model_func,
        parameter_space=param_space,
        outputs=outputs_spec,
        base_inputs=base_inputs,
        n_workers=1,
    )

    # Run Monte Carlo
    results = mc_analyzer.run(
        n_samples=500,     # increase as needed, e.g. 2000, 5000, ...
        random_state=42,
    )

    # Print summary statistics
    print()
    print(results.summary())
    print()

    # Plot histograms
    plotter = SensitivityPlotter(figsize=(8, 6))
    out_dir = os.path.join(root_dir, "montecarlo_results")
    os.makedirs(out_dir, exist_ok=True)

    for out_name, values in results.outputs.items():
        if len(values) == 0:
            continue
        fig = plotter.plot_uncertainty_hist(values, output_name=out_name)
        fname = os.path.join(out_dir, f"mc_hist_{out_name}.png")
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        print(f"Saved: {fname}")

    print("\nUncertainty analysis complete.")


if __name__ == "__main__":
    main()
