import random
import numpy as np

# --- 1. Define the Origin Model Properties (from the paper) ---

# Store the "ground truth" for each model in a dictionary.
# Values are based on descriptions in Section 2 and Figure 1.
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

# --- 2. Function to Simulate a Particle (Monte Carlo Step) ---

def simulate_cabmod_particle():
    """
    Simulates the creation of one particle for the CABMOD model.
    This mimics the paper's Monte Carlo procedure.
    """
    # Randomly pick one of the 3 models as the "origin"
    origin_model_name = random.choice(['z-MIF', 'd-MIF', 'r-MIF'])
    
    # Generate plausible starting parameters based on the chosen origin
    if origin_model_name == 'z-MIF':
        # z-MIF: Slow and small
        velocity = np.random.normal(loc=14.0, scale=2.0) # loc=mean, scale=std.dev
        mass = np.random.lognormal(mean=np.log(1e-6), sigma=0.5)
        
    elif origin_model_name == 'd-MIF':
        # d-MIF: Mid-speed and heavy
        velocity = np.random.normal(loc=18.0, scale=3.0)
        mass = np.random.lognormal(mean=np.log(10e-6), sigma=0.5)
        
    else: # r-MIF
        # r-MIF: Fast (bimodal) and small
        velocity = random.choice([np.random.normal(30.0, 5.0), 
                                  np.random.normal(55.0, 5.0)])
        mass = np.random.lognormal(mean=np.log(1e-6), sigma=0.5)

    # In the real paper, this particle is now fed to the ablation model (CABMOD).
    # We will just return its "birth" certificate.
    simulated_particle = {
        'particle_id': f'SIM_{random.randint(10000, 99999)}',
        'origin_mif': origin_model_name,  # This is the "tag" linking it to its origin
        'initial_mass_g': mass,
        'initial_velocity_kms': velocity,
        'entry_angle_deg': np.random.uniform(30.0, 60.0) # Paper used 35° for d-MIF
    }
    return simulated_particle

# --- 3. Function to Check Particle Origin (The "Tracer") ---

def check_particle_origin(particle, model_database):
    """
    Checks where a simulated particle originated by looking up its
    origin_mif tag in the metadata database.
    """
    # Get the "origin" tag from the particle's data
    mif_tag = particle.get('origin_mif')
    
    if not mif_tag:
        print(f"Error: Particle {particle.get('particle_id')} has no origin tag.")
        return

    # Look up that tag in our model database
    origin_data = model_database.get(mif_tag)
    
    if not origin_data:
        print(f"Error: Model '{mif_tag}' not found in database.")
        return

    # Print a report
    print(f"\n--- 🔎 TRACING REPORT FOR {particle['particle_id']} ---")
    print(f"  ORIGIN MODEL: {mif_tag} ({origin_data['full_name']})")
    print(f"  Source Data:  {origin_data['source_data']}")
    print(f"  Dominant Src: {origin_data['dominant_origin']}")
    print("\n  Simulated Initial Parameters:")
    print(f"    - Mass:     {particle['initial_mass_g']:.2e} g")
    print(f"    - Velocity: {particle['initial_velocity_kms']:.2f} km/s")
    print(f"    - Angle:    {particle['entry_angle_deg']:.2f} deg")
    print("--------------------------------------------------")


# --- 4. Main Execution ---

if __name__ == "__main__":
    
    # 1. Simulate the creation of 3 particles from random models
    print("Simulating 3 particles from the different MIFs...")
    particle_1 = simulate_cabmod_particle()
    particle_2 = simulate_cabmod_particle()
    particle_3 = simulate_cabmod_particle()

    # 2. Check the origin of each simulated particle
    check_particle_origin(particle_1, MIF_METADATA)
    check_particle_origin(particle_2, MIF_METADATA)
    check_particle_origin(particle_3, MIF_METADATA)