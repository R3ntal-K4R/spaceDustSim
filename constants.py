import numpy as np

# --- Physical and Environmental Constants ---
SIGMA = 5.670374419e-8    # Stefan-Boltzmann constant (W/m^2/K^4)
G0 = 9.81                 # Standard gravity at Earth's surface (m/s^2)
R_EARTH = 6.371e6         # Earth radius (m)

# --- Average Particle Parameters (from Section 7) ---
# Assuming the General Average for bulk properties
P_DENSITY = 3.0e3         # Particle density (kg/m^3)
C_SPECIFIC_HEAT = 705.0   # Specific Heat (J/kg/K)
EMISSIVITY = 0.9          # Emissivity (epsilon)
K_ACCOMMODATION = 1.0     # Energy accommodation coefficient (K)

# --- Phase Change Temperatures (Critical for Survival Tracking) ---
T_MELT_BULK = 1800.0      # K - Olivine/Pyroxene (Bulk component)
T_SUBLIMATION_COMET = 935.0 # K - Ammonium salts (Comet tracer)

# --- Empirical Survival Parameters (from Walton et al. 2024) ---
# These are used in the final back-tracing Equation 4 (Walton et al.)
# Note: These values should be adjusted during the inversion process based on
# literature constraints for the specific time period being modeled.
F_VAPOR = 0.5             # f_v: Fraction of total flux vaporized (Example value)
F_MELT = 0.7              # f_m: Fraction of surviving mass that melts (Example value)
F_LOSS_VOLATILE = 0.9     # f_loss: Fraction of volatiles lost from melted material (e.g., Nitrogen)

# --- Elemental Compositions (Beta values for Equation 4) ---
# Beta_x: Elemental composition of cosmic dust from source x (P, S, N, C)
# Beta_E: Elemental composition of terrestrial sediment (E)
# These are placeholder structures; actual values come from Supplementary Table 1 of the paper.
BETA_ASTEROIDAL = {'P': 0.001, 'S': 0.01, 'N': 0.005, 'C': 0.05}
BETA_COMETARY = {'P': 0.002, 'S': 0.02, 'N': 0.01, 'C': 0.10}
BETA_TERRESTRIAL = {'P': 0.0001, 'S': 0.0005, 'N': 0.0001, 'C': 0.001}

# --- Modern Sediment Parameter (Delta values for Equation 4) ---
# Delta_modern: Fraction of sediment mass made up of cosmic dust in modern sediments (must be provided)
DELTA_MODERN_CRYOCONITE = 0.7  # Example: Very high for cryoconite