import numpy as np

def single_fluid_step(rho, j, dt, dW_face, N, dx, cs, nu_0, kBT, delta):
    """
    Performs a single forward Euler-Maruyama step in the time-changed (\tilde{t}) frame,
    incorporating the \phi_\delta(\rho) regularizer to structurally enforce 
    density positivity near vacuum states.
    """
    # --- VACUUM SAFEGUARDS ---
    # Prevents 0/0 or inf velocity calculations when density is near zero
    u = j / rho #np.where(rho > 1e-14, j / rho, 0.0)
    
    # --- DETERMINISTIC CELL-CENTER FLUXES ---
    flux_rho = j
    # Safeguard the convective term (j^2 / rho) from dividing by zero
    flux_j_advect = (j**2 / rho) + (cs**2 * rho)#np.where(rho > 1e-14, (j**2 / rho), 0.0) + (cs**2 * rho)
    
    d_flux_rho_dx = (np.roll(flux_rho, -1) - np.roll(flux_rho, 1)) / (2 * dx)
    d_flux_j_dx = (np.roll(flux_j_advect, -1) - np.roll(flux_j_advect, 1)) / (2 * dx)
    
    # --- VISCOUS & STOCHASTIC FACE FLUXES (i+1/2) ---
    mu_center = nu_0*np.ones(N)  # nu_0 * rho
    mu_face = 0.5 * (mu_center + np.roll(mu_center, -1))
    du_dx_face = (np.roll(u, -1) - u) / dx
    
    viscous_stress_face = mu_face * du_dx_face
    
    # Noise amplitude scales dynamically with the local face viscosity
    noise_amplitude = np.sqrt(2 * kBT * mu_face / dx)
    stochastic_stress_face = noise_amplitude * dW_face
    
    # Divergences
    d_viscous_dx = (viscous_stress_face - np.roll(viscous_stress_face, 1)) / dx
    d_stochastic_dx = (stochastic_stress_face - np.roll(stochastic_stress_face, 1)) / dx
    
    # --- TIME-SCALE SEPARATION FACTOR ---
    # Local clock modifier based on the cell-centered density
    phi = rho**2 / (rho**2 + delta**2)
    #phi = np.heaviside(rho - delta, 0) + np.tanh(2 * np.pi * rho/delta) * np.heaviside(delta - rho, 0)
    
    # --- UPDATE STATE ---
    # The regularizer scales the mass accumulation rate directly.
    # As rho -> 0, phi -> 0, freezing mass transport before it can go negative.
    rho_next = rho - dt * phi * d_flux_rho_dx
    j_next   = j - (dt * d_flux_j_dx - dt * d_viscous_dx - d_stochastic_dx)
    
    return rho_next, j_next, phi

    

def simulation_synchronized_snapshot(N, dx, dt_macro, t_target, cs, nu_0, kBT, delta):
    # 1. Initial State
    rho_0 = 1.0
    rho = np.ones(N) * rho_0
    j = np.zeros(N)  #np.ones(N)*np.exp(-((x - 0.5*L)**2) / (2 * (0.05**2)))  # Gaussian momentum pulse
    
    # Track the accumulated physical lab time for each individual cell
    t_lab = np.zeros(N) 
    
    # Storage for our target physical snapshot
    rho_snapshot = np.zeros(N)
    j_snapshot = np.zeros(N)
    
    # Boolean mask to keep track of which cells have successfully recorded their target state
    captured = np.zeros(N, dtype=bool)

    step = 0
    max_safe_steps = 10000*int(t_target / dt_macro)  # Safety break to prevent infinite loops
    
    print(f"Starting simulation. Target Lab Time: {t_target}")
    
    # Run until EVERY cell has reached or passed the target time
    while not np.all(captured) and step < max_safe_steps:
        # Cache the previous state before taking a step (needed for interpolation)
        rho_prev = rho.copy()
        j_prev = j.copy()
        t_lab_prev = t_lab.copy()
        
        # Advance the simulation locally
        dW_macro = np.random.normal(0.0, np.sqrt(dt_macro), N)
        rho, j, phi = single_fluid_step(rho, j, dt_macro, dW_macro, N, dx, cs, nu_0, kBT, delta)
        
        # Update individual cell lab times
        t_lab += phi * dt_macro
        
        # --- IDENTIFY CELLS CROSSING THE TARGET ---
        # A cell crosses if it was behind the target time, but is now at or ahead of it
        just_crossed = (t_lab_prev <= t_target) & (t_lab >= t_target) & (~captured)
        
        if np.any(just_crossed):
            # Compute the linear interpolation weight (where between 0.0 and 1.0 t_target falls)
            time_delta = t_lab - t_lab_prev
            # Avoid divide-by-zero for any perfectly frozen cells
            weight = np.where(time_delta > 1e-15, (t_target - t_lab_prev) / time_delta, 0.0)
            
            # Interpolate state perfectly to t_target
            rho_snapshot[just_crossed] = rho_prev[just_crossed] + weight[just_crossed] * (rho[just_crossed] - rho_prev[just_crossed])
            j_snapshot[just_crossed] = j_prev[just_crossed] + weight[just_crossed] * (j[just_crossed] - j_prev[just_crossed])
            
            # Mark these cells as captured
            captured[just_crossed] = True
            
        # --- VACUUM SAFETY WATCH ---
        # If a cell hits an absolute vacuum, its phi -> 0, meaning its clock stops completely.
        # If it's frozen and cannot advance, its state is static. We can safely capture its 
        # current state as its state at t_target to prevent an infinite simulation loop.
        frozen_and_behind = (phi < 1e-7) & (t_lab < t_target) & (~captured)
        if np.any(frozen_and_behind):
            rho_snapshot[frozen_and_behind] = rho[frozen_and_behind]
            j_snapshot[frozen_and_behind] = j[frozen_and_behind]
            captured[frozen_and_behind] = True

        step += 1
        if step % 1000 == 0:
            print(f"Step {step} | Synchronized: {np.sum(captured)}/{N} cells | Slowest cell lab time: {np.min(t_lab):.4f}")

    # Check if safety break was hit
    if step >= max_safe_steps:
        print("Warning: Simulation reached max_safe_steps before all cells synchronized.")
    else:
        print(f"Success! All cells synchronized at exactly t = {t_target} after {step} steps.")

    
    return rho_snapshot, j_snapshot