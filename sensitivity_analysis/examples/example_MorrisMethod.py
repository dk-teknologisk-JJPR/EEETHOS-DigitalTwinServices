"""
Debug / robust example: Morris sensitivity analysis for SystemModel

- Varies a few parameters
- Runs Morris (Elementary Effects)
- Prints rankings (μ* and σ) for each output
"""

import os
import sys
import numpy as np
import warnings

warnings.filterwarnings("ignore")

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
    SensitivityAnalyzer,
)
from sensitivity_analysis.analysis.sensitivity_analyzer import OutputSpec
from DesignModel_120126_newLayout_V2 import SystemModel


# -----------------------------------------------------------------------------
# MODEL WRAPPER
# -----------------------------------------------------------------------------
def create_model_wrapper():
    def evaluate_model(inputs: dict) -> dict:
        import io

        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            model = SystemModel(inputs=inputs)
            results, ua_values = model.calculate()
        except Exception as e:
            # restore and report
            sys.stdout = old_stdout
            print(f"[MODEL ERROR] {e}")
            # return NaNs for all outputs so they are ignored
            return {
                "COP_sys": np.nan,
                "COP_HTHP": np.nan,
                "COP_steam": np.nan,
                "W_dot_tot": np.nan,
            }

        sys.stdout = old_stdout

        return {
            "COP_sys":   results.get("COP_sys",   np.nan),
            "COP_HTHP":  results.get("COP_HTHP",  np.nan),
            "COP_steam": results.get("COP_steam", np.nan),
            "W_dot_tot": results.get("W_dot_tot", np.nan),
        }

    return evaluate_model


# -----------------------------------------------------------------------------
# PARAMETERS / OUTPUTS / BASE INPUTS
# -----------------------------------------------------------------------------
def define_parameter_space() -> ParameterSpace:
    params = [
        # Parameter(
        #     name="IE_W_CP_-",
        #     min_value=0.50,
        #     max_value=0.85,
        #     distribution="triangular",
        #     dist_params={"mode": 0.70},
        #     description="Steam compressor isentropic efficiency",
        # ),
        # Parameter(
        #     name="HLF_W_CP_-",
        #     min_value=0.01,
        #     max_value=0.15,
        #     distribution="uniform",
        #     description="Steam compressor heat loss factor",
        # ),
        Parameter(
            name="T_W_BOT_degC",
            min_value=120,
            max_value=140,
            distribution="uniform",
            description="Steam cycle bottom temperature",
        ),
        Parameter(
            name="T_W_TOP_degC",
            min_value=180,
            max_value=220,
            distribution="uniform",
            description="Steam cycle top temperature",
        ),
    ]
    return ParameterSpace(params)


def define_base_inputs() -> dict:
    return {
        "HLF_W_CP_-": 0.05,
        "IE_W_CP_-": 0.70,
        "T_W_BOT_degC": 130,
        "T_W_TOP_degC": 200,
        "T_W_SC_degC": 80,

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

        "MC_RAP_IN_DRY_-": 0.05,
        "T_RAP_IN_DRY_degC": 10,
        "T_RAP_OUT_DRY_degC": 150,
        "MF_RAP_IN_DRY_TonPh": 10,
        "CHP_RAP_IN_DRY_kJPkgK": 0.8,

        "DT_W_PP_CD_K": 10,
        "Q_IN_ESRC_kW": 0,
        "epsilon_HR_HX": 15,
        "W_air_LTsteamSink_in": 0.03,
        "m_dot_frac_dryer": 0.08,
    }


def define_outputs():
    return [
        OutputSpec(name="COP_sys",   description="System COP"),
        OutputSpec(name="W_dot_tot", description="Total power [kW]"),
    ]


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------
# def main():
#     print("=" * 70)
#     print("DEBUG MORRIS SENSITIVITY ANALYSIS - SystemModel")
#     print("=" * 70)

#     model_func   = create_model_wrapper()
#     param_space  = define_parameter_space()
#     base_inputs  = define_base_inputs()
#     outputs      = define_outputs()

#     print("\nParameters:")
#     for p in param_space.parameters:
#         print(f"  {p.name}: [{p.min_value}, {p.max_value}] ({p.distribution})")

#     print("\nOutputs:")
#     for o in outputs:
#         print(f"  {o.name}")

#     analyzer = SensitivityAnalyzer(
#         model_callable=model_func,
#         parameter_space=param_space,
#         outputs=outputs,
#         base_inputs=base_inputs,
#         n_workers=1,
#     )

#     print("\n[DEBUG] About to call run_morris...")
#     try:
#         morris_results = analyzer.run_morris(
#             n_trajectories=3,  # small for testing
#             n_levels=4,
#             random_state=42,
#         )
#         print("[DEBUG] run_morris returned successfully.")
#     except Exception as e:
#         print("[DEBUG] run_morris raised an exception:")
#         import traceback
#         traceback.print_exc()
#         return

#     print("\n[DEBUG] About to print Morris rankings...")
#     try:
#         print("\n=== MORRIS RANKINGS ===")
#         for out in outputs:
#             if out.name not in morris_results:
#                 print(f"[DEBUG] No Morris result for output '{out.name}'")
#                 continue

#             res = morris_results[out.name]
#             import numpy as np
#             mu_star = np.atleast_1d(res.mu_star)
#             sigma   = np.atleast_1d(res.sigma)

#             print(f"\nOutput: {out.name}")
#             ranking_mu_star = res.get_rankings(metric="mu_star")
#             print("  Ranking by μ* (importance):")
#             for i, (name, value) in enumerate(ranking_mu_star, 1):
#                 print(f"    {i}. {name:<25} μ* = {value:.4f}")

#             ranking_sigma = res.get_rankings(metric="sigma")
#             print("  Ranking by σ (nonlinearity / interactions):")
#             for i, (name, value) in enumerate(ranking_sigma, 1):
#                 print(f"    {i}. {name:<25} σ  = {value:.4f}")
#     except Exception as e:
#         print("[DEBUG] Error while printing rankings:")
#         import traceback
#         traceback.print_exc()
#         return

#     print("\n[DEBUG] Analysis finished.")



def main():
    model_func   = create_model_wrapper()
    param_space  = define_parameter_space()
    base_inputs  = define_base_inputs()
    outputs      = define_outputs()

    analyzer = SensitivityAnalyzer(
        model_callable=model_func,
        parameter_space=param_space,
        outputs=outputs,
        base_inputs=base_inputs,
        n_workers=1,
    )

    # Run Morris
    morris_results = analyzer.run_morris(
        n_trajectories=3,  # or your preferred number
        n_levels=4,
        random_state=42,
    )

    import csv
    import os

    out_dir = os.path.join(root_dir, "morris_rankings")
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "morris_rankings.csv")

    with open(csv_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        # Header
        writer.writerow(["output", "rank", "parameter", "mu_star", "sigma"])

        for out in outputs:
            out_name = out.name
            if out_name not in morris_results:
                continue
            res = morris_results[out_name]

            # Make sure we have 1D arrays
            mu_star_array = np.atleast_1d(res.mu_star)
            sigma_array   = np.atleast_1d(res.sigma)

            # Pair parameter names with μ*
            pairs = list(zip(res.parameter_names, mu_star_array, sigma_array))
            # Sort by μ* descending
            pairs_sorted = sorted(pairs, key=lambda x: x[1], reverse=True)

            for rank, (pname, mu_star, sigma) in enumerate(pairs_sorted, start=1):
                writer.writerow([out_name, rank, pname, float(mu_star), float(sigma)])

    # Also write a simple TXT summary
    txt_path = os.path.join(out_dir, "morris_rankings.txt")
    with open(txt_path, "w") as f:
        for out in outputs:
            out_name = out.name
            if out_name not in morris_results:
                continue
            res = morris_results[out_name]
            mu_star_array = np.atleast_1d(res.mu_star)
            sigma_array   = np.atleast_1d(res.sigma)
            pairs = list(zip(res.parameter_names, mu_star_array, sigma_array))
            pairs_sorted = sorted(pairs, key=lambda x: x[1], reverse=True)

            f.write(f"Output: {out_name}\n")
            for rank, (pname, mu_star, sigma) in enumerate(pairs_sorted, start=1):
                f.write(f"  {rank:2d}. {pname:<25} mu*={mu_star:.4f}, sigma={sigma:.4f}\n")
            f.write("\n")

    # No need to rely on prints; just ensure you see these files
    # morris_rankings/morris_rankings.csv
    # morris_rankings/morris_rankings.txt

if __name__ == "__main__":
    main()


    
