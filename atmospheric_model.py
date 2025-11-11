import numpy as np
from scipy.integrate import solve_ivp
from constants import P_DENSITY, K_ACCOMMODATION, C_SPECIFIC_HEAT, SIGMA, EMISSIVITY

# --- Atmospheric Density Model ---
def calculate_rho(altitude_y):
    """
    Approximation of atmospheric density rho (kg/m^3) as a function of altitude y (m).
    This needs to be a realistic model (e.g., U.S. Standard Atmosphere model profile).
    """
    # Placeholder: Replace with a realistic exponential or segmented model (e.g., from US Standard Atmosphere)
    H = 7000.0  # Scale height (m) - placeholder value
    RHO_0 = 1.225 # kg/m^3 at sea level
    # Assuming altitude y is the distance from surface (R_EARTH + y(t))
    rho = RHO_0 * np.exp(-altitude_y / H)
    return rho

# --- Core ODE System for Particle Motion and Heating ---
def ode_system(t, state, entry_angle):
    """
    Defines the system of 4 coupled first-order ODEs:
    [dy/dt, dv/dt, dT/dt, dr/dt] = f(t, state)

    State vector: [y (altitude from surface), v (velocity), T (temperature), r (radius)]
    """
    y, v, T, r = state
    
    # Check for non-physical states (e.g., hitting the ground or fully ablated)
    if y <= 0 or r <= 0:
        return [0, 0, 0, 0]

    # Time-dependent parameters
    rho = calculate_rho(y) # Atmospheric density
    m = (4/3) * np.pi * r**3 * P_DENSITY  # Mass
    A = np.pi * r**2                     # Projected Area
    S = 4 * np.pi * r**2                 # Surface Area
    
    # --- 1. Rate of Change of Altitude (dy/dt) ---
    dy_dt = -v * np.cos(entry_angle) # Assuming downward velocity is positive

    # --- 2. Rate of Change of Velocity (dv/dt) ---
    # F_D = (1/2) * rho * C_D * A * v^2  (C_D ~ 1 for hypersonic, ~2 for perfect inelastic)
    # Using the drag model from the paper's context (proportional to rho*A*v^2)
    CD = 2.0 # Simple approximation for drag coefficient
    F_D = 0.5 * rho * CD * A * v**2
    
    dv_dt = G0 - (F_D / m) # F=ma: g - F_D/m

    # --- 3. Rate of Change of Temperature (dT/dt) ---
    # dT/dt = (Heating - Cooling) / (m*C)
    # Heating (Convective): Q_in = (1/2) * K * rho * A * v^3
    # Cooling (Radiative): Q_rad = sigma * epsilon * S * T^4
    Q_in = 0.5 * K_ACCOMMODATION * rho * A * v**3
    Q_rad = SIGMA * EMISSIVITY * S * T**4
    
    dT_dt = (Q_in - Q_rad) / (m * C_SPECIFIC_HEAT)

    # --- 4. Rate of Change of Radius/Mass (dr/dt) ---
    # Ablation is complex. For a first run, assume dr/dt is 0 (no ablation/mass loss).
    # To implement ablation (Walton Eq. 4, f_v > 0), you'd need the heat of ablation Q:
    # dM/dt = -C_H * (S * rho * V^3) / (2 * Q)
    dr_dt = 0.0 # Simplification: Assume NO ablation for this forward model.
    # The back-tracing will rely on the empirical f_v factor from constants.py
    
    return [dy_dt, dv_dt, dT_dt, dr_dt]

# --- Simulation Runner ---
def simulate_entry(r0, v0, altitude_start=100000, angle=np.pi/2, T0=273.15, t_span=(0, 100)):
    """
    Runs the forward simulation for a single particle using SciPy's ODE solver.
    """
    initial_state = [altitude_start, v0, T0, r0]
    
    # Integrate the system of ODEs
    # Use 'events' to stop when y <= 0 (hits surface) or T reaches T_MELT_BULK
    
    solution = solve_ivp(
        lambda t, state: ode_system(t, state, angle),
        t_span,
        initial_state,
        method='RK45',
        dense_output=True,
    )
    
    # Return the final state for analysis
    final_state = solution.y[:, -1]
    
    # Determine if particle survived (y > 0)
    survived = final_state[0] <= 0 # Reached ground (y approx 0)
    peak_temp = np.max(solution.y[2, :])
    
    return survived, final_state, peak_temp
