import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from atmospheric_model import simulate_entry
from constants import (
    DELTA_MODERN_CRYOCONITE, F_VAPOR, F_MELT, F_LOSS_VOLATILE, 
    BETA_ASTEROIDAL, BETA_COMETARY, BETA_TERRESTRIAL, T_MELT_BULK, 
    T_SUBLIMATION_COMET
)

# --- Step 1: Generate Initial Population ---
def generate_initial_population(num_particles):
    """
    Generates a synthetic starting population (size, velocity, angle)
    based on observed distributions (e.g., bimodal).
    """
    print(f"Generating synthetic population of {num_particles} particles...")
    
    # Placeholder: Bimodal Size Distribution (r0 in meters)
    r_small = np.random.lognormal(mean=np.log(1e-5), sigma=0.5, size=num_particles // 2)
    r_large = np.random.lognormal(mean=np.log(1e-4), sigma=0.5, size=num_particles - (num_particles // 2))
    r0 = np.concatenate([r_small, r_large])

    # Placeholder: Velocity Distribution (v0 in m/s)
    # Cometary (fast) vs. Asteroidal (slow)
    v0_comet = np.random.normal(loc=50000, scale=10000, size=num_particles // 2)
    v0_asteroid = np.random.normal(loc=15000, scale=5000, size=num_particles - (num_particles // 2))
    v0 = np.concatenate([v0_comet, v0_asteroid])
    
    # Angle (pi/2 is vertical entry) - Cosine distribution is often used
    angle = np.random.rand(num_particles) * (np.pi / 2)
    
    # Composition Assignment (Placeholder based on velocity)
    source = np.array(['COMETARY'] * (num_particles // 2) + ['ASTEROIDAL'] * (num_particles - (num_particles // 2)))

    data = pd.DataFrame({
        'r0': r0, 'v0': v0, 'angle': angle, 'source': source,
        'comp_P': [BETA_COMETARY['P'] if s == 'COMETARY' else BETA_ASTEROIDAL['P'] for s in source],
        'comp_N': [BETA_COMETARY['N'] if s == 'COMETARY' else BETA_ASTEROIDAL['N'] for s in source],
        'T_melt': [T_SUBLIMATION_COMET if s == 'COMETARY' else T_MELT_BULK for s in source]
    })
    return data

# --- Step 2: Implement Walton et al. (2024) Equation 4 ---
def calculate_gamma(F_x, epsilon_x, beta_x, element, delta_modern=DELTA_MODERN_CRYOCONITE):
    """
    Implements the back-tracing formula (Equation 4) from Walton et al. (2024).
    
    F_x: Fraction of flux from source x (e.g., F_cometary)
    epsilon_x: Scaling factor (early flux / modern flux) for source x
    beta_x: Elemental concentration of source x
    
    This function calculates the predicted element concentration (gamma) in the sediment.
    """
    # Theta_x = F_x * delta_modern * epsilon_x
    # We simplify by assuming F_x is the tuned parameter (epsilon_x is bundled into the scaling)
    theta_x = epsilon_x * delta_modern
    
    # Terms for Asteroidal (A) and Cometary (C) flux
    x_sources = ['ASTEROIDAL', 'COMETARY']
    
    # Numerator summation (Flux * Concentration)
    sum_numerator = 0
    # Denominator summation (Flux * Survival Fraction)
    sum_denominator = 0
    
    for source in x_sources:
        # Use the source-specific beta value
        beta = beta_x[source][element] 
        
        # Use the source-specific scaling factor (epsilon_x is the array we are tuning)
        if source == 'ASTEROIDAL':
            eps = epsilon_x[0]
        else: # COMETARY
            eps = epsilon_x[1]
            
        theta = eps * delta_modern

        # Survival term = (1-fv) * (theta * fm * floss + theta * (1-fm))
        # Note: (1-fv) accounts for vaporization loss.
        # Note 2: We use the *global* empirical survival factors F_VAPOR, F_MELT, etc., as advised by the paper.

        survival_factor_concentration = (1 - F_VAPOR) * (
            theta * F_MELT * F_LOSS_VOLATILE + 
            theta * (1 - F_MELT)
        )
        
        # The numerator term (Flux * Concentration)
        sum_numerator += survival_factor_concentration * beta

        # The denominator term (Flux * Survival Fraction) - Concentration-independent part
        sum_denominator += (1 - F_VAPOR) * (
            theta * F_MELT * F_LOSS_VOLATILE + 
            theta * (1 - F_MELT)
        )

    # Add Terrestrial (Endogenous) components
    numerator = sum_numerator + (1 - delta_modern) * BETA_TERRESTRIAL[element]
    denominator = sum_denominator + (1 - delta_modern)
    
    gamma = numerator / denominator
    return gamma

# --- Step 3: Back-Tracing Inversion (Optimization) ---
def objective_function(epsilon_x, target_gamma_P, target_gamma_C):
    """
    The function to minimize for the back-tracing process.
    It calculates the difference (error) between the model-predicted gamma 
    and the actual observed gamma from the sediment.
    
    We tune the epsilon_x (flux scaling factors) to minimize this error.
    """
    
    # Constraints: epsilon_x must be non-negative (flux cannot be negative)
    if np.any(epsilon_x < 0):
        return 1e10 # Return high error for invalid parameters
        
    # Calculate model gamma for key elements (P and C used as primary tracers)
    gamma_P_model = calculate_gamma(F_x=None, epsilon_x=epsilon_x, beta_x={'ASTEROIDAL': BETA_ASTEROIDAL, 'COMETARY': BETA_COMETARY}, element='P')
    gamma_C_model = calculate_gamma(F_x=None, epsilon_x=epsilon_x, beta_x={'ASTEROIDAL': BETA_ASTEROIDAL, 'COMETARY': BETA_COMETARY}, element='C')
    
    # Error: Sum of Squared Differences (Chi-squared approach)
    error = (gamma_P_model - target_gamma_P)**2 + (gamma_C_model - target_gamma_C)**2
    
    return error

# --- Main Execution Block ---
if __name__ == '__main__':
    start_time = time.time()
    NUM_PARTICLES = 40000
    
    # --- Example Observed Data (Simulating a high-flux early Earth sediment) ---
    # These are the target values your model must match.
    OBSERVED_GAMMA_P = 0.005 # Target P concentration in sediment
    OBSERVED_GAMMA_C = 0.08  # Target C concentration in sediment
    
    print("--- SCUDEM Cosmic Dust Back-Tracing Model ---")
    
    # Step 1: Initialize the particle set
    # Note: We don't actually need to run the full ODE simulation for the Walton Eq. 4 inversion.
    # The ODE model (atmospheric_model.py) is used primarily to validate the empirical 
    # survival factors (f_v, f_m) used in constants.py.
    # We focus here on the analytical back-tracing using Equation 4.

    # Step 3: Run the Inversion (Tuning for flux scaling factors)
    print("\n--- Running Back-Tracing Inversion (Walton Eq. 4) ---")
    
    # Initial guess for [epsilon_asteroidal, epsilon_cometary] - starting near modern (1.0)
    initial_epsilon = [1.0, 1.0] 
    
    # Bounds: Flux must be between 0 and 10000x modern flux (as per paper)
    bounds = [(0, 10000), (0, 10000)]

    result = minimize(
        objective_function,
        initial_epsilon,
        args=(OBSERVED_GAMMA_P, OBSERVED_GAMMA_C),
        method='L-BFGS-B',
        bounds=bounds
    )
    
    if result.success:
        tuned_epsilon = result.x
        print("\nINVERSION SUCCESSFUL.")
        print("Tuned Flux Scaling Factors (Early Flux / Modern Flux):")
        print(f"  Asteroidal (epsilon_A): {tuned_epsilon[0]:.2f}x")
        print(f"  Cometary (epsilon_C): {tuned_epsilon[1]:.2f}x")
        
        # Validation
        final_error = objective_function(tuned_epsilon, OBSERVED_GAMMA_P, OBSERVED_GAMMA_C)
        print(f"Final Error (Squared Difference): {final_error:.6e}")
        
    else:
        print("\nINVERSION FAILED:", result.message)

    end_time = time.time()
    print(f"\n--- Total execution time: {end_time - start_time:.2f} seconds ---")

    # Future Development: Add visualization of results (e.g., comparison plot)
