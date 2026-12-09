import numpy as np
import matplotlib.pyplot as plt
from FD_step import single_fluid_step

def verify_equilibrium_statistics(N, dx, dt_macro, t_equilibration, t_sampling, num_samples, cs, nu_0, kBT, delta, rho_0):
    """
    Validates simulated equilibrium fluctuations against the Fluctuation-Dissipation theorem.
    
    1. Runs the system from rest up to t_equilibration to reach a steady state.
    2. Collects num_samples of synchronized spatial profiles over t_sampling.
    3. Calculates means and variances, comparing them directly to theory.
    """
    
    # Start with a perfectly flat, uniform fluid at rest
    rho = np.ones(N) * rho_0
    j = np.zeros(N) 
    
    # Track physical lab time elapsed for each cell
    t_lab = np.zeros(N)
    
    # -------------------------------------------------------------
    # PHASE 1: EQUILIBRATION
    # -------------------------------------------------------------
    print(f"Phase 1: Equilibrating the system until t = {t_equilibration}...")
    step = 0
    while np.min(t_lab) < t_equilibration:
        dW_macro = np.random.normal(0.0, np.sqrt(dt_macro), N)
        # Assumes single_fluid_step returns (rho, j, phi)
        rho, j, phi = single_fluid_step(rho, j, dt_macro, dW_macro, N, dx, cs, nu_0, kBT, delta)
        t_lab += phi * dt_macro
        step += 1
        
    print(f"Equilibration complete after {step} steps. System is in steady-state equilibrium.")
    
    # -------------------------------------------------------------
    # PHASE 2: SYNCHRONIZED SAMPLING 
    # -------------------------------------------------------------
    t_lab_sample = np.zeros(N) 
    t_targets = np.linspace(0.0, t_sampling, num_samples)
    
    # Pre-allocate matrices to hold space-time sample frames
    sampled_rho = np.zeros((num_samples, N))
    sampled_j = np.zeros((num_samples, N))
    
    # Track which frame index each individual cell is currently trying to populate
    current_target_idx = np.zeros(N, dtype=int)
    
    print(f"Phase 2: Collecting {num_samples} synchronized production samples...")
    step = 0
    while not np.all(current_target_idx >= num_samples):
        rho_prev = rho.copy()
        j_prev = j.copy()
        t_lab_prev = t_lab_sample.copy()
        
        dW_macro = np.random.normal(0.0, np.sqrt(dt_macro), N)
        rho, j, phi = single_fluid_step(rho, j, dt_macro, dW_macro, N, dx, cs, nu_0, kBT, delta)
        t_lab_sample += phi * dt_macro
        
        # Multi-target synchronization tracking
        for idx in range(N):
            while current_target_idx[idx] < num_samples:
                t_target = t_targets[current_target_idx[idx]]
                
                # Only interpolate if the target time rests strictly between the previous and current step
                if t_lab_prev[idx] <= t_target <= t_lab_sample[idx]:
                    time_delta = t_lab_sample[idx] - t_lab_prev[idx]
                    weight = (t_target - t_lab_prev[idx]) / time_delta if time_delta > 1e-15 else 0.0
                    
                    # Interpolate state variables 
                    r_interp = rho_prev[idx] + weight * (rho[idx] - rho_prev[idx])
                    j_interp = j_prev[idx] + weight * (j[idx] - j_prev[idx])
                    
                    sampled_rho[current_target_idx[idx], idx] = r_interp
                    sampled_j[current_target_idx[idx], idx] = j_interp
                    
                    current_target_idx[idx] += 1
                
                elif t_lab_sample[idx] < t_target:
                    # If the target is in the future, stop checking for this cell on this step
                    break
                    
                else:
                    # Guard rail: If the clock somehow jumped completely past a target 
                    # without hitting the bracket (e.g. numerical edge case), catch up 
                    # by moving to the next target instead of spinning infinitely.
                    current_target_idx[idx] += 1
        step += 1

    # -------------------------------------------------------------
    # PHASE 3: STATISTICAL ANALYSIS & COMPARISON
    # -------------------------------------------------------------
    # Flatten the arrays to pool all spatial and temporal evaluations together 
    flat_rho = sampled_rho.flatten()
    flat_j = sampled_j.flatten()
    
    sim_mean_rho = np.mean(flat_rho)
    sim_var_rho = np.var(flat_rho)
    
    sim_mean_j = np.mean(flat_j )
    sim_var_j = np.var(flat_j)
    
    # Theoretical Expected Variances
    expected_var_rho = (rho_0 * kBT) / (cs**2 * dx)
    expected_var_j = (rho_0 * kBT) / dx    
    # Calculate Percentage Errors
    error_var_rho = abs(sim_var_rho - expected_var_rho) / expected_var_rho * 100
    error_var_j = abs(sim_var_j - expected_var_j) / expected_var_j * 100
    
    # Print Comparison Report
    print("\n" + "="*65)
    print(f"{'QUANTITY':<15} | {'SIMULATED':<12} | {'THEORETICAL':<12} | {'ERROR (%)':<10}")
    print("-"*65)
    print(f"{'Mean rho':<15} | {sim_mean_rho:<12.5f} | {rho_0:<12.5f} | {abs(sim_mean_rho-rho_0)/rho_0*100:<10.2f}%")
    print(f"{'Var rho':<15} | {sim_var_rho:<12.5e} | {expected_var_rho:<12.5e} | {error_var_rho:<10.2f}%")
    print(f"{'Mean j':<15} | {sim_mean_j:<12.5f} | {0.0:<12.5f} | N/A")
    print(f"{'Var j':<15} | {sim_var_j:<12.5e} | {expected_var_j:<12.5e} | {error_var_j:<10.2f}%")
    print("="*65 + "\n")
    
    # -------------------------------------------------------------
    # PHASE 4: PROBABILITY DISTRIBUTION PLOTS
    # -------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Density Histogram vs Analytical Gaussian Curve
    axes[0].hist(flat_rho, bins=60, density=True, alpha=0.6, color='royalblue', edgecolor='black', label='Simulated $\\rho$')
    r_axis = np.linspace(np.min(flat_rho), np.max(flat_rho), 200)
    gaussian_rho = (1.0 / np.sqrt(2 * np.pi * expected_var_rho)) * np.exp(-((r_axis - rho_0)**2) / (2 * expected_var_rho))
    axes[0].plot(r_axis, gaussian_rho, 'r--', lw=2.5, label='Theory (Gaussian)')
    axes[0].set_title("Density Fluctuations")
    axes[0].set_xlabel("Density ($\\rho$)")
    axes[0].set_ylabel("Probability Density")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Current Histogram vs Analytical Gaussian Curve
    axes[1].hist(flat_j, bins=60, density=True, alpha=0.6, color='darkorange', edgecolor='black', label='Simulated $j$')
    j_axis = np.linspace(np.min(flat_j), np.max(flat_j), 200)
    gaussian_j = (1.0 / np.sqrt(2 * np.pi * expected_var_j)) * np.exp(-(j_axis**2) / (2 * expected_var_j))
    axes[1].plot(j_axis, gaussian_j, 'r--', lw=2.5, label='Theory (Gaussian)')
    axes[1].set_title("Current Fluctuations")
    axes[1].set_xlabel("Current ($j$)")
    axes[1].set_ylabel("Probability Density")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

    return sampled_rho, sampled_j, t_targets


if __name__ == "__main__":
    N = 64
    L = 1.0
    dx = L / N
    dt_macro = 1e-5
    cs = 1.5              # Sound speed
    nu_0 = 0.1            # Kinematic viscosity scale
    kBT = 5e-3            # Thermal energy 
    rho_0 = 1.0
    delta = 0.1
    t_equilibration = 5.0
    t_sampling = 5.0
    num_samples = 2000
    sampled_rho, sampled_j, t_targets = verify_equilibrium_statistics(N, dx, dt_macro, t_equilibration, t_sampling, num_samples, cs, nu_0, kBT, delta, rho_0)
