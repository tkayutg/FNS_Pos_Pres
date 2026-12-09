import numpy as np
import matplotlib.pyplot as plt
from FD_step import single_fluid_step

def estimate_min_density_distribution(
    M, N, L, dx, dt_macro, n_steps,
    cs, nu_0, kBT, delta,
    sample_every, seed=None
):
    """
    Estimate the distribution of instantaneous and running
    minimum density over M independent realisations.

    Failed realisations are treated as absorbing: they are
    no longer evolved, but their running minimum is retained.
    """

    rng = np.random.default_rng(seed)

    # Times at which we record the statistics
    sample_steps = np.unique(
        np.append(np.arange(0, n_steps + 1, sample_every), n_steps)
    )
    n_samples = len(sample_steps)

    # Rows: sampled times; columns: independent realisations
    running_minima = np.zeros((n_samples, M))
    instantaneous_minima = np.full((n_samples, M), np.nan)
    survival_probability = np.zeros(n_samples)

    x = np.linspace(0, L, N, endpoint=False)

    for m in range(M):

        # Initial conditions
        rho = np.ones(N)
        j = np.exp(-((x - 0.5 * L)**2) / (2 * 0.05**2))

        alive = True
        running_min = np.min(rho)

        sample_idx = 0

        # Record initial state
        running_minima[sample_idx, m] = running_min
        instantaneous_minima[sample_idx, m] = running_min
        survival_probability[sample_idx] = 1.0

        sample_idx += 1

        for n in range(1, n_steps + 1):

            if alive:

                dW_macro = rng.normal(
                    0.0, np.sqrt(dt_macro), N
                )

                rho, j, phi = single_fluid_step(
                    rho, j, dt_macro, dW_macro,
                    N, dx, cs, nu_0, kBT, delta
                )

                # Check for finite density values
                if np.all(np.isfinite(rho)):

                    instantaneous_min = np.min(rho)

                    # Update the minimum encountered so far
                    running_min = min(running_min, instantaneous_min)

                    # Once positivity is lost, stop this realisation
                    alive = np.all(rho > 0)

                else:
                    instantaneous_min = -np.inf
                    running_min = -np.inf
                    alive = False

            else:
                instantaneous_min = np.nan

            # Record at the requested sampling steps
            if n == sample_steps[sample_idx]:

                running_minima[sample_idx, m] = running_min
                instantaneous_minima[sample_idx, m] = instantaneous_min

                sample_idx += 1

        # End of this realisation

        if (m + 1) % 100 == 0:
            print(f"Completed {m + 1}/{M} realisations")

    # Calculate survival probability at each sampled time
    for k in range(n_samples):
        survival_probability[k] = np.mean(
            running_minima[k, :] > 0
        )

    return (
        sample_steps,
        running_minima,
        instantaneous_minima,
        survival_probability
    )

if __name__ == "__main__":
    M = 1000
    N = 64
    L = 1.0
    dx = L / N
    dt_macro = 1e-5
    cs = 1.5              # Sound speed
    nu_0 = 0.1            # Kinematic viscosity scale
    kBT = 5e-3            # Thermal energy 
    rho_0 = 1.0
    n_steps = 15000
    sample_every = 100
    delta = 0.1

    steps, running_minima, instantaneous_minima, P_positive = (
        estimate_min_density_distribution(
            M, N, L, dx, dt_macro, n_steps,
            cs, nu_0, kBT, delta,
            sample_every=sample_every,
            seed=42
        )
    )

    # Statistics of the running minimum
    mean_min = np.mean(running_minima, axis=1)
    min_min = np.min(running_minima, axis=1)
    median_min = np.quantile(running_minima, 0.50, axis=1)
    q01 = np.quantile(running_minima, 0.01, axis=1)
    q05 = np.quantile(running_minima, 0.05, axis=1)
    q10 = np.quantile(running_minima, 0.10, axis=1)
    
    plt.figure(figsize=(9, 5))

    plt.plot(steps, mean_min, label="Mean Minimum")
    plt.plot(steps, min_min, label="Absolute Minimum")
    # plt.plot(steps, median_min, label="Median")
    # plt.plot(steps, q10, label="10th percentile")
    # plt.plot(steps, q05, label="5th percentile")
    # plt.plot(steps, q01, label="1st percentile")

    plt.axhline(0, color="black", linestyle="--")

    plt.xlabel(r"Time Steps")
    plt.ylabel(r"Running minimum density $\rho_{\min}$")
    plt.title("Running minimum density")

    plt.legend()
    plt.grid()
    plt.show()


    # Select five times across the simulation
    selected_indices = np.linspace(
        0, len(steps) - 1, 5, dtype=int
    )

    fig, axes = plt.subplots(
        1, len(selected_indices),
        figsize=(16, 4),
        sharey=True
    )

    for ax, idx in zip(axes, selected_indices):

        ax.hist(
            running_minima[idx, :],
            bins=40,
            density=True,
            alpha=0.7
        )

        ax.axvline(0, color="black", linestyle="--")

        ax.set_title(
            rf"$steps={steps[idx]:.3f}$"
        )
        ax.set_xlabel(r"$\rho_{\min}$")
        ax.grid()

    axes[0].set_ylabel("Probability density")

    fig.suptitle("Distribution of the running minimum density")
    plt.tight_layout()
    plt.show()
    
    
    deltas = [0.01, 0.05, 0.1, 0.2]
    plt.figure(figsize=(8, 5))
    for delta in deltas:
        steps, running_minima, instantaneous_minima, P_positive = (
                estimate_min_density_distribution(
                    M, N, L, dx, dt_macro, n_steps,
                    cs, nu_0, kBT, delta,
                    sample_every=sample_every,
                    seed=42
                )
            )

        plt.plot(steps, P_positive, lw=2, label=f"$\\delta = {delta}$")

    plt.xlabel(r"Number of Time Steps")
    plt.ylabel("Probability of maintaining positivity")
    plt.ylim(0, 1.05)
    plt.title(f"Noise Strength $k_B T = {kBT}$")
    plt.grid()
    plt.legend()
    plt.show()

