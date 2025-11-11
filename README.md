# Cosmic Dust Simulation Project

This project contains two primary Python-based models for simulating the atmospheric entry and survivability of cosmic dust particles.

## Project Overview

The goal of this project is to model the behavior of cosmic dust particles as they enter Earth's atmosphere. It includes two distinct simulations:

1.  **Back-Tracing Model:** A simplified model based on the work of Walton et al. (2024) that analytically determines the likely source of cosmic dust (cometary vs. asteroidal) based on sediment composition.
2.  **Monte Carlo Survivability Simulation:** A more advanced forward model that simulates the atmospheric entry of individual particles with randomized initial conditions to determine their survivability. This model also traces the origin of each particle to one of three source populations.

## File Descriptions

-   `Main.py`: The main script for the back-tracing model. It uses an optimization function to match observed sediment compositions.
-   `constants.py`: Contains the physical constants, elemental compositions, and empirical parameters used by the back-tracing model.
-   `atmospheric_model.py`: Defines the system of ordinary differential equations (ODEs) for the back-tracing model, simulating particle motion and heating.
-   `scudem5.py`: The main script for the Monte Carlo survivability simulation. It generates a population of particles from different origin models and simulates their atmospheric entry.
-   `particle_check.py`: A standalone script that provides the logic for simulating particle origins. This logic has been integrated into `scudem5.py`.

## How to Run

### Back-Tracing Model

To run the back-tracing model, execute `Main.py`:

```bash
python3 Main.py
```

This script will run quickly and print the tuned flux scaling factors for asteroidal and cometary sources, as well as the total execution time.

#### Back-Tracing Model Logic

The back-tracing model, implemented in `Main.py`, is designed to work backward from geological evidence (sediment composition) to infer the composition of cosmic dust in the early solar system. Here’s a step-by-step breakdown of its logic:

##### 1. The Goal: Reconstructing Ancient Cosmic Dust

The primary question the model addresses is: **Given the chemical composition of an ancient sediment layer, what was the original mix of asteroidal vs. cometary dust that created it?**

It operates on the assumption that the elements in the sediment originate from three sources:
-   Dust from asteroids (`ASTEROIDAL`)
-   Dust from comets (`COMETARY`)
-   Native terrestrial material (`TERRESTRIAL`)

##### 2. The Starting Point: Observed Sediment Data

The model begins with known chemical compositions from a specific sediment sample. In the code, these are the target values the model must match:
-   `OBSERVED_GAMMA_P`: The observed concentration of Phosphorus (P).
-   `OBSERVED_GAMMA_C`: The observed concentration of Carbon (C).

##### 3. The Core Logic: Walton et al. (2024) Equation 4

The heart of the model is the `calculate_gamma` function, which implements a formula to *predict* the final concentration of an element in the sediment based on a mix of sources and their survival rates.

-   **Source Concentration (`beta_x`)**: The model uses predefined elemental compositions for asteroidal, cometary, and terrestrial materials, stored in `constants.py`.
-   **Survival Rate**: The model accounts for atmospheric entry losses. Not all dust survives; some is vaporized (`F_VAPOR`), some melts (`F_MELT`), and some loses volatile elements (`F_LOSS_VOLATILE`). The formula incorporates these factors.
-   **Flux Scaling Factors (`epsilon_x`)**: This is the key unknown. The model solves for `epsilon_x`, which represents how the ancient dust flux differed from today's:
    -   `epsilon_asteroidal`: A multiplier for the asteroidal dust flux (e.g., 50x modern levels).
    -   `epsilon_cometary`: A multiplier for the cometary dust flux.

##### 4. The "Back-Tracing" Process: Optimization

The model uses an optimization algorithm to find the `epsilon_x` values that make the predicted sediment composition match the observed composition.

1.  **`objective_function`**: This function calculates the "error" (the squared difference) between the model's prediction and the observed values for a given pair of `epsilon_x` guesses.
2.  **`scipy.optimize.minimize`**: This function systematically adjusts the `epsilon_x` values to find the combination that minimizes the error, effectively "back-tracing" to the most likely ancient dust flux conditions.

It is important to note that this back-tracing process is **iterative**. While the `minimize` function is called only once, it internally performs many iterations, repeatedly calling the `objective_function` with refined guesses to converge on the optimal solution.

##### 5. The Result: A Window into the Past

A successful optimization yields a pair of tuned `epsilon` values, providing a quantitative estimate of the cosmic dust environment in Earth's past. For example, a result of `Asteroidal (epsilon_A): 50.00x` and `Cometary (epsilon_C): 150.00x` would suggest that the asteroidal dust flux was 50 times higher and the cometary flux 150 times higher than modern levels.

### Monte Carlo Survivability Simulation

To run the Monte Carlo simulation, execute `scudem5.py`:

```bash
python3 scudem5.py
```

This script will simulate 2000 particles with randomized initial conditions. It will print its progress to the console and, upon completion, generate a scatter plot named `monte_carlo_survivability.png`.

**Caching:** The script now includes a caching feature. The first time you run the simulation, it will save the results to a file named `simulation_cache.pkl`. On subsequent runs, it will load the results from this file, which is much faster than re-running the simulation. If you want to run a new simulation, simply delete the `simulation_cache.pkl` file.

## Key Parameters and Constants

This section details the important inputs and constants used in the models.

### Back-Tracing Model (`Main.py`, `constants.py`)

-   **`OBSERVED_GAMMA_P`, `OBSERVED_GAMMA_C`**: These are the target elemental concentrations (Phosphorus and Carbon) in the sediment that the model tries to match. These are the primary inputs for the inversion.
-   **`BETA_ASTEROIDAL`, `BETA_COMETARY`, `BETA_TERRESTRIAL`**: These dictionaries define the elemental composition (P, S, N, C) of dust from asteroidal, cometary, and terrestrial sources, respectively.
-   **`F_VAPOR`**: The fraction of the total cosmic dust flux that is vaporized upon atmospheric entry.
-   **`F_MELT`**: The fraction of the surviving (non-vaporized) mass that melts.
-   **`F_LOSS_VOLATILE`**: The fraction of volatile elements (like Nitrogen) lost from the melted portion of the dust.
-   **`DELTA_MODERN_CRYOCONITE`**: The fraction of modern sediment mass that is composed of cosmic dust. This is used as a baseline for the back-tracing calculation.

### Monte Carlo Simulation (`scudem5.py`)

The simulation is primarily controlled by two dataclasses and the particle origin models:

-   **`EnvConstants`**: Holds environmental constants that are not specific to the particle, such as:
    -   `GM_E`: Earth's standard gravitational parameter.
    -   `R_E`: Mean Earth radius.
    -   Constants related to air properties (specific heat ratio, gas constant, viscosity).

-   **`GrainParameters`**: Holds particle-specific, material-dependent constants, such as:
    -   `P_GRAIN`: The density of the dust particle.
    -   `EMISSIVITY`: The particle's surface emissivity, controlling radiative cooling.
    -   `CP_GRAIN`: The specific heat of the particle material.
    -   `T_ABLATE`: The temperature at which the particle begins to ablate (lose mass).
    -   `H_ABLATE`: The latent heat of ablation.

-   **`MIF_METADATA`**: A dictionary defining the three particle origin models used to generate the initial population for the Monte Carlo simulation:
    -   **`z-MIF` (Zodiacal Dust Cloud Model)**: Represents particles from Jupiter Family Comets. Typically slow and small.
    -   **`d-MIF` (Spaceborne Detector Model)**: Represents particles from the Near-Earth impactor population. Typically mid-speed and heavier.
    -   **`r-MIF` (Radar Model)**: Represents particles from sporadic meteoroid sources. Typically fast and small, with a bimodal velocity distribution.

-   **`NUM_PARTICLES_TO_SIMULATE`**: The total number of particles to simulate in the Monte Carlo run. This is set to 2000 for a statistically robust result.
-   **`CACHE_FILE`**: The name of the file used to cache simulation results (`simulation_cache.pkl`).

## Dependencies

This project requires the following Python libraries:

-   `numpy`
-   `pandas`
-   `scipy`
-   `matplotlib`

You can install them using pip:

```bash
pip install numpy pandas scipy matplotlib
