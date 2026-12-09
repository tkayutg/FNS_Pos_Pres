import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from FD_step import single_fluid_step

def animate_synchronized_simulation(N, L, dx, x, dt_macro, t_max, num_frames, cs, nu_0, kBT, delta, rho_0):
    """
    Runs the time-dilated FNS simulation, captures synchronized snapshots 
    at uniform physical lab times, and animates the profiles.
    """
    # 1. Initial State
    rho = np.ones(N) * rho_0
    j = np.ones(N) * np.exp(-((x - 0.5*L)**2) / (2 * (0.05**2)))  # Gaussian momentum pulse
    
    # Track the accumulated physical lab time for each individual cell
    t_lab = np.zeros(N) 
    
    # 2. Define our uniform physical lab time targets for the animation frames
    t_targets = np.linspace(0.0, t_max, num_frames)
    
    # Storage arrays for our synchronized animation frames
    # Shape: (num_frames, N)
    history_rho = np.zeros((num_frames, N))
    history_j = np.zeros((num_frames, N))
    
    # Save the initial state as frame 0
    history_rho[0, :] = rho.copy()
    history_j[0, :] = j.copy()
    
    # Store total mass for each synchronized frame
    history_mass = np.zeros(num_frames)

    # Initial mass
    history_mass[0] = dx * np.sum(history_rho[0, :])
    
    # Array to track which target index each individual cell is currently hunting for
    # E.g., cell 0 might be looking for target 1, while a slow cell is still looking for target 1
    current_target_idx = np.ones(N, dtype=int) 
    
    step = 0
    max_safe_steps = 2000000  # High safety break for long animations
    
    print(f"Starting simulation loop to collect {num_frames} synchronized frames...")
    
    # Run until EVERY cell has reached the final target time frame
    while not np.all(current_target_idx >= num_frames) and step < max_safe_steps:
        # Cache the previous state before taking a step (needed for interpolation)
        rho_prev = rho.copy()
        j_prev = j.copy()
        t_lab_prev = t_lab.copy()
        
        # Advance the simulation locally
        dW_macro = np.random.normal(0.0, np.sqrt(dt_macro), N)
        # Note: Assumes your single_fluid_step function returns (rho, j, phi)
        rho, j, phi = single_fluid_step(rho, j, dt_macro, dW_macro, N, dx, cs, nu_0, kBT, delta)
        
        # Update individual cell lab times
        t_lab += phi * dt_macro
        
        # --- MULTI-TARGET CROSSING CHECK ---
        # We check cells that have not finished all frames yet
        active_cells = current_target_idx < num_frames
        
        if np.any(active_cells):
            # Fetch the specific target time each active cell is currently looking for
            tgt_times = t_targets[current_target_idx[active_cells]]
            t_p = t_lab_prev[active_cells]
            t_c = t_lab[active_cells]
            
            # A cell crosses its current target if it was behind it, but is now at or ahead of it
            just_crossed = (t_p <= tgt_times) & (t_c >= tgt_times)
            
            if np.any(just_crossed):
                # Indices relative to the entire grid
                grid_indices = np.where(active_cells)[0][just_crossed]
                
                for idx in grid_indices:
                    t_target = t_targets[current_target_idx[idx]]
                    time_delta = t_lab[idx] - t_lab_prev[idx]
                    
                    # Compute interpolation weight
                    weight = (t_target - t_lab_prev[idx]) / time_delta if time_delta > 1e-15 else 0.0
                    
                    # Interpolate state into the appropriate frame slot
                    history_rho[current_target_idx[idx], idx] = rho_prev[idx] + weight * (rho[idx] - rho_prev[idx])
                    history_j[current_target_idx[idx], idx] = j_prev[idx] + weight * (j[idx] - j_prev[idx])
                    
                    # Move this specific cell's target tracker forward to the next frame
                    current_target_idx[idx] += 1
        
        # --- VACUUM SAFETY WATCH ---
        # If a cell freezes entirely (phi -> 0), copy its current state to all remaining frames
        frozen_and_behind = (phi < 1e-7) & (current_target_idx < num_frames)
        if np.any(frozen_and_behind):
            grid_indices = np.where(frozen_and_behind)[0]
            for idx in grid_indices:
                rem_frames = np.arange(current_target_idx[idx], num_frames)
                history_rho[rem_frames, idx] = rho[idx]
                history_j[rem_frames, idx] = j[idx]
                current_target_idx[idx] = num_frames  # Mark cell as fully done

        step += 1
        if step % 5000 == 0:
            print(f"Step {step} | Mean frame reached: {np.mean(current_target_idx)-1:.1f}/{num_frames-1} | Slowest cell time: {np.min(t_lab):.4f}")

    if step >= max_safe_steps:
        print("Warning: Max safety steps hit. Array padding may occur.")
    else:
        print(f"Success! All frames synchronized after {step} iterations.")

    history_mass = dx * np.sum(history_rho, axis=1)

    # -------------------------------------------------------------
    # 3. ANIMATION BLOCK
    # -------------------------------------------------------------
    fig, (ax_rho, ax_j) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    fig.subplots_adjust(hspace=0.2)
    
    # Initialize lines with frame 0 data
    line_rho, = ax_rho.plot(x, history_rho[0], color='blue', lw=2)
    line_j, = ax_j.plot(x, history_j[0], color='orange', lw=2)
    
    # Setup plot aesthetic scaling boundaries 
    ax_rho.set_ylim(np.min(history_rho) * 0.9, np.max(history_rho) * 1.1)
    ax_j.set_ylim(np.min(history_j) - 0.1, np.max(history_j) + 0.1)
    ax_rho.set_xlim(x[0], x[-1])
    
    ax_rho.set_ylabel("Density ($\\rho$)")
    ax_j.set_ylabel("Momentum ($j$)")
    ax_j.set_xlabel("Position ($x$)")
    
    #time_text = ax_rho.set_title("Physical Lab Time: 0.0000", fontsize=14)
    
    # Initialise title
    time_text = ax_rho.set_title(
        f"Physical Time: {t_targets[0]:.4f} | "
        f"Total Mass: {history_mass[0]:.6f}",
        fontsize=14
    )

    def update_frame(frame_idx):
        line_rho.set_ydata(history_rho[frame_idx, :])
        line_j.set_ydata(history_j[frame_idx, :])

        time_text.set_text(
            f"Physical Time: {t_targets[frame_idx]:.4f} | "
            f"Total Mass: {history_mass[frame_idx]:.6f}"
        )

        return line_rho, line_j, time_text

    ani = FuncAnimation(
        fig,
        update_frame,
        frames=num_frames,
        interval=50,
        blit=False
    )

    plt.show()
    
    plt.show()
    return ani


if __name__ == "__main__":
    N = 64
    L = 1.0
    dx = L / N
    dt_macro = 1e-5
    cs = 1.5              # Sound speed
    nu_0 = 0.1            # Kinematic viscosity scale
    kBT = 1e-3            # Thermal energy 
    rho_0 = 1.0
    delta = 0.1
    t_final = 1.0
    num_frames = 100
    x = np.linspace(0, L, N, endpoint=False)
    animate_synchronized_simulation(N, L, dx, x, dt_macro, t_final, num_frames, cs, nu_0, kBT, delta, rho_0)
