from __future__ import annotations
import math
# --- FIX 1: Added 'replace' to the import ---
from dataclasses import dataclass, field, replace
from typing import Callable, Tuple, Dict, List
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch  # for the small legend key
from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy.integrate import solve_ivp
import time
import random
import pickle
import os
import argparse

# -----------------------------------------------------------------------------
# Fundamental constants (placeholders you MUST set for real runs)
# -----------------------------------------------------------------------------

# --- Earth / Environment Constants ---
# Values confirmed from standard sources (NASA, textbooks)
@dataclass(frozen=True)
class EnvConstants:
    """Holds all environmental, non-particle-specific constants."""
    GM_E: float = 3.986004418e14  # m^3/s^2, Earth's standard gravitational parameter
    R_E: float = 6_371_000.0     # m, mean Earth radius
    GAMMA_AIR: float = 1.4       # -, ratio of specific heats for dry air (approx)
    R_AIR: float = 287.05        # J/(kg*K), specific gas constant for air
    SIGMA_SB: float = 5.670374419e-8  # W/(m^2*K^4), Stefan–Boltzmann
    T_BG: float = 3.0            # K, background radiative temperature (approx)
    # Sutherland’s viscosity law constants (AIR)
    MU0: float = 1.716e-5        # Pa*s at T0
    T0_SUTH: float = 273.15      # K
    S_SUTH: float = 110.4        # K Sutherland constant
    # Molecular kinetic parameters for mean free path (Knudsen)
    K_BOLTZ: float = 1.380649e-23   # J/K
    D_AIR: float = 3.7e-10           # m, effective molecular diameter
    M_AIR: float = 0.02897           # kg/mol, mean molar mass of air

# --- Particle / Grain Parameters ---
@dataclass(frozen=True)
class GrainParameters:
    """Holds all particle-specific, material-dependent constants."""
    # Main properties
    P_GRAIN: float = 3200.0         # kg/m^3, grain density
    EMISSIVITY: float = 0.9         # -, surface emissivity
    CP_GRAIN: float = 750.0         # J/(kg*K), specific heat
    # Ablation
    T_ABLATE: float = 1800.0        # K, ablation "onset"
    H_ABLATE: float = 6.0e6         # J/kg, latent heat for ablation
    # Interaction coefficients
    K_EN_ACCOM: float = 1.0         # -, FM energy accommodation
    ETA_HEAT: float = 0.3           # -, fraction of convective heat absorbed
    # Heating coverage factor (will be capped to 0.5 in the calc below per FIX)
    HEATING_COVERAGE: float = 1.0
    # Drag modeling
    CD_HIGH_RE: float = 1.1         # -, continuum drag cap
    # Cunningham slip correction coefficients (kept for completeness; not used in continuum blend per FIX)
    CUN_A1: float = 1.257
    CUN_A2: float = 0.4
    CUN_A3: float = 1.1
    # Sutton–Graves hypersonic heating constant for AIR (units-sensitive!)
    K_SG: float = 1.74e-4           # W*s^3/(m^4.5*kg^0.5)
    # Numerics
    MIN_MASS: float = 1e-15         # kg, terminate when mass is below this

# -----------------------------------------------------------------------------
# Particle Origin Simulation (from particle_check.py)
# -----------------------------------------------------------------------------
MIF_METADATA = {
    'z-MIF': {
        'full_name': 'Zodiacal Dust Cloud Model',
        'source_data': 'Infrared observations (IRAS)',
        'dominant_origin': 'Jupiter Family Comets (JFCs)',
        'avg_velocity_kms': 14.0,
        'median_mass_g': 1e-6  # 1 µg
    },
    'd-MIF': {
        'full_name': 'Spaceborne Detector Model',
        'source_data': 'LDEF impact craters',
        'dominant_origin': 'Near-Earth impactor population',
        'avg_velocity_kms': 18.0,
        'median_mass_g': 10e-6 # 10 µg
    },
    'r-MIF': {
        'full_name': 'Radar Model',
        'source_data': 'HPLA radar head echoes',
        'dominant_origin': 'Sporadic meteoroid sources (Apex, Helion)',
        'avg_velocity_kms': 'Bimodal (30 or 55)', # Special case
        'median_mass_g': 1e-6  # 1 µg
    }
}

def simulate_cabmod_particle():
    """
    Simulates the creation of one particle for the CABMOD model.
    Returns a dictionary with initial parameters in SI units (kg, m/s).
    """
    origin_model_name = random.choice(['z-MIF', 'd-MIF', 'r-MIF'])
    
    if origin_model_name == 'z-MIF':
        velocity_kms = np.random.normal(loc=14.0, scale=2.0)
        mass_g = np.random.lognormal(mean=np.log(1e-6), sigma=0.5)
    elif origin_model_name == 'd-MIF':
        velocity_kms = np.random.normal(loc=18.0, scale=3.0)
        mass_g = np.random.lognormal(mean=np.log(10e-6), sigma=0.5)
    else: # r-MIF
        velocity_kms = random.choice([np.random.normal(30.0, 5.0), 
                                      np.random.normal(55.0, 5.0)])
        mass_g = np.random.lognormal(mean=np.log(1e-6), sigma=0.5)

    return {
        'origin_mif': origin_model_name,
        'initial_mass_kg': mass_g / 1000.0,
        'initial_velocity_ms': velocity_kms * 1000.0,
        'entry_angle_deg': np.random.uniform(30.0, 60.0)
    }

# -----------------------------------------------------------------------------
# Helper data structures
# -----------------------------------------------------------------------------
@dataclass
class Atmosphere:
    """Atmospheric state at altitude h."""
    rho: float    # kg/m^3
    T: float      # K
    p: float      # Pa
    a: float      # m/s, speed of sound
    mu: float     # Pa*s, dynamic viscosity
    lam: float    # m, mean free path

# -----------------------------------------------------------------------------
# Atmosphere & physical property models
# -----------------------------------------------------------------------------
# --- US Standard Atmosphere 1976 Data ---
USSA76_TABLE = np.array([
    [0.0, 288.15, 1.01325e+05, 1.2250],
    [1000.0, 281.65, 8.9876e+04, 1.1117],
    [2000.0, 275.15, 7.9501e+04, 1.0066],
    [3000.0, 268.65, 7.0121e+04, 0.9093],
    [4000.0, 262.15, 6.1660e+04, 0.8194],
    [5000.0, 255.65, 5.4048e+04, 0.7364],
    [6000.0, 249.15, 4.7217e+04, 0.6601],
    [7000.0, 242.65, 4.1105e+04, 0.5900],
    [8000.0, 236.15, 3.5651e+04, 0.5258],
    [9000.0, 229.65, 3.0801e+04, 0.4671],
    [10000.0, 223.15, 2.6500e+04, 0.4135],
    [11000.0, 216.65, 2.2700e+04, 0.3648],
    [12000.0, 216.65, 1.9364e+04, 0.3119],
    [13000.0, 216.65, 1.6510e+04, 0.2666],
    [14000.0, 216.65, 1.4080e+04, 0.2279],
    [15000.0, 216.65, 1.2008e+04, 0.1948],
    [16000.0, 216.65, 1.0243e+04, 0.1665],
    [17000.0, 216.65, 8.7347e+03, 0.1423],
    [18000.0, 216.65, 7.4496e+03, 0.1216],
    [19000.0, 216.65, 6.3533e+03, 0.1039],
    [20000.0, 216.65, 5.4193e+03, 0.0889],
    [25000.0, 221.55, 2.5158e+03, 0.0401],
    [30000.0, 226.51, 1.1719e+03, 0.0184],
    [35000.0, 236.51, 5.5841e+02, 0.0084],
    [40000.0, 250.35, 2.7840e+02, 0.0039],
    [45000.0, 264.19, 1.4289e+02, 0.0019],
    [50000.0, 270.65, 7.5955e+01, 0.0009],
    [60000.0, 247.02, 2.1958e+01, 0.0003],
    [70000.0, 221.79, 5.2212e+00, 8.28e-05],
    [80000.0, 196.65, 1.0353e+00, 1.85e-05],
    [90000.0, 186.87, 1.6438e-01, 3.42e-06],
    [100000.0, 210.32, 2.5025e-02, 4.14e-07],
    [110000.0, 240.00, 4.4149e-03, 6.42e-08],
    [120000.0, 240.00, 8.4633e-04, 1.23e-08],
    [130000.0, 240.00, 1.6225e-04, 2.36e-09],
    [140000.0, 240.00, 3.1099e-05, 4.53e-10],
    [150000.0, 240.00, 5.9608e-06, 8.68e-11],
    [160000.0, 240.00, 1.1428e-06, 1.66e-11]
])

USSA76_H = USSA76_TABLE[:, 0]
USSA76_T = USSA76_TABLE[:, 1]
USSA76_P = USSA76_TABLE[:, 2]
USSA76_RHO = USSA76_TABLE[:, 3]

def sutherland_mu(T: float, consts: EnvConstants) -> float:
    """Dynamic viscosity via Sutherland's law (air). Units: Pa*s."""
    return consts.MU0 * (T / consts.T0_SUTH)**1.5 * (consts.T0_SUTH + consts.S_SUTH) / (T + consts.S_SUTH)

def mean_free_path_from_kinetic(p: float, T_air: float, consts: EnvConstants) -> float:
    """Mean free path (lambda) using kinetic theory."""
    return consts.K_BOLTZ * T_air / (math.sqrt(2.0) * math.pi * (consts.D_AIR**2) * max(p, 1e-12))

def atmosphere_at(h: float, consts: EnvConstants) -> Atmosphere:
    """Atmospheric properties at altitude h (meters)."""
    T_air = np.interp(h, USSA76_H, USSA76_T, left=USSA76_T[0], right=USSA76_T[-1])
    p = np.interp(h, USSA76_H, USSA76_P, left=USSA76_P[0], right=USSA76_P[-1])
    rho = np.interp(h, USSA76_H, USSA76_RHO, left=USSA76_RHO[0], right=USSA76_RHO[-1])
    if p <= 0.0:
        p = 1e-12
    mu = sutherland_mu(T_air, consts)
    a = math.sqrt(consts.GAMMA_AIR * consts.R_AIR * T_air)
    lam = mean_free_path_from_kinetic(p, T_air, consts)
    return Atmosphere(rho=rho, T=T_air, p=p, a=a, mu=mu, lam=lam)

def wind_at(h: float, consts: EnvConstants) -> np.ndarray:
    """Atmosphere wind vector u_atm at altitude h [m/s]."""
    return np.array([0.0, 0.0, 0.0])

# -----------------------------------------------------------------------------
# Regime indicators and blended models
# -----------------------------------------------------------------------------
def regime_indicators(atm: Atmosphere, V_rel: float, r_p: float) -> Tuple[float, float, float]:
    """Compute Re, Ma, Kn given local atmosphere, relative speed, particle size."""
    Re = atm.rho * V_rel * (2.0 * r_p) / max(atm.mu, 1e-12)
    Ma = V_rel / max(atm.a, 1e-12)
    Kn = atm.lam / max(r_p, 1e-12)
    return Re, Ma, Kn

def cunningham_correction(Kn: float, params: GrainParameters) -> float:
    """Cunningham slip correction (not used in continuum branch per FIX)."""
    if Kn <= 0.0:
        return 1.0
    return 1.0 + 2.0 * Kn * (params.CUN_A1 + params.CUN_A2 * math.exp(-params.CUN_A3 / max(Kn, 1e-12)))

def cd_continuum(Re: float, Ma: float, params: GrainParameters) -> float:
    """Continuum Cd for a sphere: Schiller–Naumann with high-Re cap."""
    Re_pos = max(Re, 1e-12)
    Cd = 24.0 / Re_pos * (1.0 + 0.15 * (Re_pos**0.687))
    Cd = min(Cd, params.CD_HIGH_RE)
    return Cd

def cd_free_molecular() -> float:
    """Free-molecular Cd for a small sphere with diffuse reemission."""
    return 2.0  # rough canonical value

def cd_blended(Kn: float, Re: float, Ma: float, params: GrainParameters) -> float:
    """
    FIX: Remove Cunningham division in the continuum blend.
    We blend between Cd_fm and Cd_cont directly to avoid under-drag in slip/transitional flow.
    """
    w = Kn / (1.0 + Kn)
    Cd_fm = cd_free_molecular()
    Cd_cont = cd_continuum(Re, Ma, params)
    return w * Cd_fm + (1.0 - w) * Cd_cont

def q_convective_blended(atm: Atmosphere, V_rel: float, r_p: float, Kn: float, params: GrainParameters) -> float:
    """Convective / FM heating blend."""
    w = Kn / (1.0 + Kn)
    q_fm = 0.5 * params.K_EN_ACCOM * atm.rho * (V_rel**3)
    Rn = max(r_p, 1e-9)
    q_sg = params.K_SG * math.sqrt(atm.rho / Rn) * (V_rel**3)
    return w * q_fm + (1.0 - w) * q_sg

# -----------------------------------------------------------------------------
# Core model: derivatives
# -----------------------------------------------------------------------------
def gravity_accel(r_vec: np.ndarray, consts: EnvConstants) -> np.ndarray:
    """Central gravity acceleration: g(r) = -GM * r / |r|^3"""
    r = np.linalg.norm(r_vec)
    if r <= consts.R_E:
        r = consts.R_E
    return -consts.GM_E * r_vec / (r**3)

def geometry_from_mass(m: float, params: GrainParameters) -> Tuple[float, float, float]:
    """Return (r_p, A_cross, S_area) from mass m and grain density P_GRAIN."""
    m_pos = max(m, 1e-18)
    r_p = (3.0 * m_pos / (4.0 * math.pi * params.P_GRAIN)) ** (1.0 / 3.0)
    A = math.pi * (r_p**2)
    S = 4.0 * math.pi * (r_p**2)
    return r_p, A, S

def make_derivatives_func(consts: EnvConstants, params: GrainParameters) -> Callable[[float, np.ndarray], np.ndarray]:
    """Factory to create the state derivative function, closing over constants."""
    def derivatives(t: float, y: np.ndarray) -> np.ndarray:
        """Compute dy/dt for state y = [x,y_alt,z, vx,vy,vz, m, T]."""
        x, y_alt, z, vx, vy, vz, m, T = y
        r_vec = np.array([x, y_alt, z], dtype=float)
        v_vec = np.array([vx, vy, vz], dtype=float)
        r_norm = max(np.linalg.norm(r_vec), consts.R_E)
        h = r_norm - consts.R_E
        
        # Atmosphere, relative velocity
        atm = atmosphere_at(h, consts)
        u_atm = wind_at(h, consts)
        w_vec = v_vec - u_atm
        V_rel = max(np.linalg.norm(w_vec), 1e-9)
        r_p, A_cross, S_area = geometry_from_mass(m, params)
        Re, Ma, Kn = regime_indicators(atm, V_rel, r_p)
        Cd = cd_blended(Kn, Re, Ma, params)
        w_hat = w_vec / V_rel
        F_D = -0.5 * atm.rho * Cd * A_cross * (V_rel**2) * w_hat
        a_grav = gravity_accel(r_vec, consts)
        a_vec = a_grav + (F_D / m if m > 0.0 else 0.0)
            
        # Heating
        q_conv = q_convective_blended(atm, V_rel, r_p, Kn, params)
        # FIX (Heating area): use projected area in BOTH limits; cap coverage at 0.5
        w = Kn / (1.0 + Kn)
        A_heat = A_cross * (1.0 - w) + A_cross * w  # == A_cross
        A_heat *= min(params.HEATING_COVERAGE, 0.5)
        P_in = params.ETA_HEAT * q_conv * A_heat
        
        # Radiative sink; blend background vs local air by Kn
        T_rad = w * consts.T_BG + (1.0 - w) * atm.T
        P_rad = params.EMISSIVITY * consts.SIGMA_SB * S_area * (T**4 - T_rad**4)
        
        surplus = P_in - P_rad  # Net power (W)
        if T < params.T_ABLATE:
            dmdt = 0.0
            dTdt = (surplus / (m * params.CP_GRAIN)) if m > 0.0 else 0.0
        else:
            if surplus > 0.0 and m > 0.0:
                dmdt = - surplus / max(params.H_ABLATE, 1e3)
                dTdt = 0.0
            else:
                dmdt = 0.0
                dTdt = (surplus / (m * params.CP_GRAIN)) if m > 0.0 else 0.0
        
        dydt = np.zeros_like(y)
        dydt[0:3] = v_vec
        dydt[3:6] = a_vec
        dydt[6] = dmdt
        dydt[7] = dTdt
        return dydt
    return derivatives

# -----------------------------------------------------------------------------
# Event functions for the solver
# -----------------------------------------------------------------------------
def make_event_ground_impact(consts: EnvConstants) -> Callable[[float, np.ndarray], float]:
    """Event: stop when altitude h <= 0."""
    def event_ground_impact(t: float, y: np.ndarray) -> float:
        r_norm = np.linalg.norm(y[0:3])
        h = r_norm - consts.R_E
        return h
    event_ground_impact.terminal = True
    event_ground_impact.direction = -1
    return event_ground_impact

def make_event_ablated(params: GrainParameters) -> Callable[[float, np.ndarray], float]:
    """Event: stop when mass m <= MIN_MASS."""
    def event_ablated(t: float, y: np.ndarray) -> float:
        m = y[6]
        return m - params.MIN_MASS
    event_ablated.terminal = True
    event_ablated.direction = -1
    return event_ablated

# -----------------------------------------------------------------------------
# Trajectory simulator
# -----------------------------------------------------------------------------
@dataclass
class TrajectoryResult:
    """Holds the outcome of a single trajectory simulation."""
    survived: bool
    t_final: float
    h_final: float
    v_final: float
    m_final: float
    t_peak_temp: float = 0.0
    peak_temp: float = 0.0
    solution: object = field(default=None, repr=False)
    hit_ground: bool = False
    fully_ablated: bool = False

def simulate_trajectory(
    y0: np.ndarray,
    derivs_func: Callable,
    events: List[Callable],
    t_max: float,
    consts: EnvConstants,
    params: GrainParameters
) -> TrajectoryResult:
    """
    Integrates a single trajectory using scipy.solve_ivp.
    Returns a TrajectoryResult indicating the fate.
    """
    sol = solve_ivp(
        fun=derivs_func,
        t_span=(0.0, t_max),
        y0=y0,
        events=events,
        method='Radau',
        rtol=1e-7,
        atol=1e-9
    )
    t_final = sol.t[-1]
    final_state = sol.y[:, -1]
    h_final = np.linalg.norm(final_state[0:3]) - consts.R_E
    v_final = np.linalg.norm(final_state[3:6])
    m_final = final_state[6]
    
    T_history = sol.y[7, :]
    peak_temp = np.max(T_history)
    t_peak_temp = sol.t[np.argmax(T_history)]

    hit_ground = (len(sol.t_events) > 0) and (len(sol.t_events[0]) > 0)
    fully_ablated = (len(sol.t_events) > 1) and (len(sol.t_events[1]) > 0)
    survived = bool(hit_ground and (m_final > params.MIN_MASS))

    return TrajectoryResult(
        survived=survived,
        t_final=t_final,
        h_final=h_final,
        v_final=v_final,
        m_final=m_final,
        t_peak_temp=t_peak_temp,
        peak_temp=peak_temp,
        solution=sol,
        hit_ground=hit_ground,
        fully_ablated=fully_ablated
    )

# -----------------------------------------------------------------------------
# Survivability study functions
# -----------------------------------------------------------------------------
def create_initial_state(h0: float, V0: float, gamma_deg: float, m0: float, T0: float, consts: EnvConstants) -> np.ndarray:
    """Helper to construct y0 for a planar entry."""
    gamma_rad = math.radians(gamma_deg)
    x0, y0, z0 = 0.0, consts.R_E + h0, 0.0
    vx0 = V0 * math.cos(gamma_rad)
    vy0 = -V0 * math.sin(gamma_rad)
    vz0 = 0.0
    return np.array([x0, y0, z0,  vx0, vy0, vz0,  m0,  T0], dtype=float)

def run_monte_carlo_study(
    consts: EnvConstants,
    base_params: GrainParameters,
    num_particles: int,
    h0: float,
    T0: float,
    t_max: float
) -> List[Dict]:
    """
    Runs a Monte Carlo simulation for a number of randomly generated particles.
    Returns a list of dictionaries, each containing the results for one particle.
    """
    derivs_func = make_derivatives_func(consts, base_params)
    events_list = [
        make_event_ground_impact(consts),
        make_event_ablated(base_params)
    ]
    
    results_list = []
    start_time = time.time()
    
    for i in range(num_particles):
        particle_props = simulate_cabmod_particle()
        m0 = particle_props['initial_mass_kg']
        v0 = particle_props['initial_velocity_ms']
        gamma_deg = particle_props['entry_angle_deg']
        
        y0 = create_initial_state(h0, v0, gamma_deg, m0, T0, consts)
        
        try:
            result = simulate_trajectory(y0, derivs_func, events_list, t_max, consts, base_params)
            
            results_list.append({
                'origin': particle_props['origin_mif'],
                'm0_kg': m0,
                'v0_ms': v0,
                'survived': result.survived
            })
            
            if (i + 1) % 50 == 0:
                print(f"  Simulated {i+1}/{num_particles} particles...")

        except Exception as e:
            print(f"ERROR on sim (m0={m0:.2e}, v0={v0:.1f}): {e}")

    end_time = time.time()
    print(f"--- Monte Carlo Study Complete. Total time: {end_time - start_time:.2f} s ---")
    return results_list

def plot_monte_carlo_results(
    results: List[Dict],
    title_label: str,
    output_filename: str
):
    """
    Generates a scatter plot of the Monte Carlo simulation results.
    """
    fig, ax = plt.subplots(figsize=(12, 9))
    
    markers = {'z-MIF': 'o', 'd-MIF': 's', 'r-MIF': '^'}
    
    for result in results:
        color = 'green' if result['survived'] else 'red'
        marker = markers.get(result['origin'], 'x')
        ax.scatter(
            result['v0_ms'] / 1000.0,  # Convert to km/s for plotting
            result['m0_kg'],
            color=color,
            marker=marker,
            alpha=0.7,
            s=50  # marker size
        )

    ax.set_yscale('log')
    ax.set_xlabel('Initial Velocity (km/s)', fontsize=12)
    ax.set_ylabel('Initial Mass (kg)', fontsize=12)
    ax.set_title(f'Monte Carlo Survivability Simulation\n({title_label})', fontsize=14)
    ax.grid(True, which="both", ls="--", c='0.7')

    legend_handles = [
        plt.Line2D([0], [0], marker='o', color='w', label='z-MIF (JFCs)', markerfacecolor='gray', markersize=10),
        plt.Line2D([0], [0], marker='s', color='w', label='d-MIF (NEOs)', markerfacecolor='gray', markersize=10),
        plt.Line2D([0], [0], marker='^', color='w', label='r-MIF (Sporadic)', markerfacecolor='gray', markersize=10),
        Patch(facecolor='green', edgecolor='black', label='Survived'),
        Patch(facecolor='red', edgecolor='black', label='Ablated'),
    ]
    ax.legend(handles=legend_handles, title='Particle Origin & Fate', loc='upper right')

    print(f"Saving plot to {output_filename}...")
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    plt.close(fig)

# -----------------------------------------------------------------------------
# Main execution: Run the study
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    # --- Argument Parsing ---
    parser = argparse.ArgumentParser(description="Run SCUDEM Monte Carlo simulation.")
    parser.add_argument('--force-new', action='store_true', help='Force a new simulation, ignoring any existing cache file.')
    args = parser.parse_args()

    # --- 1. Define Global and Material Constants ---
    consts = EnvConstants()

    # Base parameters (C-type/olivine-like).
    base_params = GrainParameters(
        P_GRAIN=3200.0,
        EMISSIVITY=0.9,
        CP_GRAIN=750.0,
        H_ABLATE=6.0e6,
        K_EN_ACCOM=1.0,
        ETA_HEAT=0.3,
        HEATING_COVERAGE=1.0,
        CD_HIGH_RE=1.1,
        K_SG=1.74e-4,
        MIN_MASS=1e-15,
        T_ABLATE=1800.0  # Using a baseline ablation temp
    )

    # --- 2. Study Fixed Parameters ---
    H0 = 150_000.0
    T0 = 300.0
    T_MAX = 10000.0
    NUM_PARTICLES_TO_SIMULATE = 40000
    CACHE_FILE = "simulation_cache.pkl"

    # --- 3. Run Monte Carlo Simulation (with Caching) ---
    if not args.force_new and os.path.exists(CACHE_FILE):
        print(f"--- Loading results from cache file: {CACHE_FILE} ---")
        with open(CACHE_FILE, 'rb') as f:
            simulation_results = pickle.load(f)
    else:
        if args.force_new and os.path.exists(CACHE_FILE):
            print(f"--- '--force-new' flag detected. Running new simulation. ---")

        print(f"--- Starting Monte Carlo Simulation for {NUM_PARTICLES_TO_SIMULATE} particles ---")
        simulation_results = run_monte_carlo_study(
            consts,
            base_params,
            num_particles=NUM_PARTICLES_TO_SIMULATE,
            h0=H0,
            T0=T0,
            t_max=T_MAX
        )
        print(f"--- Saving results to cache file: {CACHE_FILE} ---")
        with open(CACHE_FILE, 'wb') as f:
            pickle.dump(simulation_results, f)

    # --- 4. Plot Results ---
    plot_monte_carlo_results(
        simulation_results,
        title_label=f"{len(simulation_results)} Simulated Particles (from cache)" if os.path.exists(CACHE_FILE) and not args.force_new else f"{NUM_PARTICLES_TO_SIMULATE} Simulated Particles",
        output_filename="monte_carlo_survivability.png"
    )

    print("\n--- Simulation and plotting complete. ---")
    print("Check your folder for 'monte_carlo_survivability.png'.")
