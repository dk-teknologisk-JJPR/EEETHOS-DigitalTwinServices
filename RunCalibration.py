
import numpy as np
from aixcalibuha import CalibrationClass, Calibrator, MultipleClassCalibrator
from ebcpy import FMU_API
import Settings
from pymoo.factory import get_sampling
import time
import os

start = time.time()

def main(
        calibration_period:str="",
        n_cpu: int = 1,
        fixed_parameters:dict={},
        framework: str = "scipy_differential_evolution",#"pymoo",
        method: str = "best1bin",#"nsga2",
        cd: str = os.getcwd(),
        fmu: str = "",
        DataReal: dict = {},
        inputs: dict = {},
        output_interval: int = 60
        ): 
    
    # Delete folders related to previously extracted FMUs
    Settings.DelExFMU() 
    validation = False
    # ## Setup
    
    sim_api = FMU_API(cd=cd,
                   model_name=cd+fmu,
                   log_fmu=False,
                   n_cpu=n_cpu)
    
    cal_class, validation_class = Settings.main(cd=cd,
                                                calibration_period = calibration_period,
                                                fmu = fmu,
                                                DataReal = DataReal,
                                                inputs = inputs,
                                                output_interval = output_interval)
        
    # ## Calibration and optimization settings
    
    kwargs_calibrator = {"timedelta": 7200,
                         "save_files": False,
                         "verbose_logging": True,
                         "show_plot": True,
                         "create_tsd_plot": True,
                         "save_tsd_plot": True,
                         "plot_file_type": "png",
                         "fail_on_error": False,
                         "ret_val_on_error": np.NAN,
                         "max_itercount": 250
                         }

    # Specify solver-specific keyword-arguments depending on the solver and method you will use
    kwargs_scipy_dif_evo = {"maxiter": 30,
                            "popsize": 50,
                            "mutation": (0.5, 1),
                            "recombination": 0.7,
                            "seed": None,
                            "polish": True,
                            "init": 'latinhypercube',
                            "atol": 0}
    kwargs_dlib_min = {"num_function_calls": int(1e9),
                       "solver_epsilon": 0}
    kwargs_scipy_min = {"x0": [30,60,40,1,1,1,40,40,1000,1000],
                        "tol": None,
                        "options": {"maxfun": 1},
                        "constraints": None,
                        "jac": None,
                        "hess": None,
                        "hessp": None}
    kwargs_pymoo = {"pop_size": 50,
                    "sampling": "real_random",  # Notice that changing Hyper-Parameters may change pop size.
                    "selection": "random",
                    "crossover": "real_sbx",
                    "mutation": "real_pm",
                    "eliminate_duplicates": True,
                    # "termination":get_termination("n_eval", 2),
                    "n_offsprings": None}

    # Merge the dictionaries into one.

    if framework == "scipy_differential_evolution":
        kwargs_optimization = kwargs_scipy_dif_evo
    elif framework == "scipy_minimize":
        kwargs_optimization = kwargs_scipy_min
    elif framework == "dlib_minimize":
        kwargs_optimization = kwargs_dlib_min
    elif framework == "pymoo":
        kwargs_optimization = kwargs_pymoo
    else:
        kwargs_optimization = {}
        
    # Check if pymoo is being used for Multiprocessing
    if framework != "pymoo" and sim_api.n_cpu > 1:
        raise TypeError(f"Given framework {framework} does not support Multiprocessing."
                        f"Please use pymoo as your framework.")
    
    modelica_calibrator = Calibrator(
        cd=sim_api.cd,
        sim_api=sim_api,
        calibration_class=cal_class,
        fixed_parameters=fixed_parameters,
        **kwargs_calibrator)
        
    # ## Calibration
    # Start the calibration process
    # modelica_calibrator._apply_start_time_method(start_time = 0)
   
    result = modelica_calibrator.calibrate(
        framework=framework,
        method=method,
        **kwargs_optimization
    )
    # ## Validation
    # Start the validation process
    if validation == True:
        modelica_calibrator.validate(
            validation_class = validation_class,
            calibration_result = result
        )
    # Close the simulation api:
    sim_api.close()
    return result

if __name__ == "__main__":
    calibration_results = main(    
    )
    
    end = time.time()

