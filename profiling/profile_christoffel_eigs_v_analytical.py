"""Compare the cost of the analytical solution of the Christoffel eigenvalues for TI medium vs computing the full matrix and using np.linalg.eigvals."""

import time

import matplotlib.pyplot as plt
import numpy as np

from tti.elastic.christoffel import ti_christoffel_matrix, ti_eigenvalues


def eigvals_approach(
    A: np.ndarray,
    C: np.ndarray,
    F: np.ndarray,
    L: np.ndarray,
    N: np.ndarray,
    zeta: np.ndarray,
) -> np.ndarray:
    """Wrap np.linalg.eigvals around ti_christoffel_matrix."""
    return np.linalg.eigvals(ti_christoffel_matrix(A, C, F, L, N, zeta))


def profile_operation(func, *args, n_runs=100, warmup=10):
    """Profile a function with multiple runs."""
    # Warmup
    for _ in range(warmup):
        func(*args)

    # Timing runs
    times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        result = func(*args)
        end = time.perf_counter()
        times.append(end - start)

    return np.array(times), result


def main():
    """Run profiling comparison."""
    # Test different batch sizes
    batch_sizes = [1, 10, 100, 1_000, 10_000, 100_000]
    rng = np.random.default_rng(42)

    print("Profiling eigenvalue claculation methods")
    print("Number of runs: 100 (after 10 warmup runs)\n")
    print(
        f"{'Batch Size':<12} {'Analytical (ms)':<22} {'Via eigvals (ms)':<22} {'Speedup':<10}"
    )
    print("-" * 75)

    # Store results for plotting
    means_analytical = []
    stds_analytical = []
    means_eigvals = []
    stds_eigvals = []

    for n in batch_sizes:
        # Create random TTI tensor parameters
        A = rng.uniform(200, 300, n)
        C = rng.uniform(200, 300, n)
        F = rng.uniform(50, 100, n)
        L = rng.uniform(50, 100, n)
        N = rng.uniform(50, 100, n)

        # Create random path directions
        zeta = rng.uniform(0, np.pi / 2, 10)

        # Profile analytical approach
        times_analytical, result_analytical = profile_operation(
            ti_eigenvalues, A, C, F, L, N, zeta
        )
        mean_analytical = np.mean(times_analytical) * 1000  # Convert to ms
        std_analytical = np.std(times_analytical) * 1000

        # Profile eigvals approach
        times_eigvals, result_eigvals = profile_operation(
            eigvals_approach, A, C, F, L, N, zeta
        )
        mean_eigvals = np.mean(times_eigvals) * 1000
        std_eigvals = np.std(times_eigvals) * 1000

        # Verify results are the same (within numerical precision)
        assert np.allclose(
            np.sort(result_analytical), np.sort(result_eigvals), rtol=1e-10
        ), f"Results differ for batch size {n}"

        # Store results
        means_analytical.append(mean_analytical)
        stds_analytical.append(std_analytical)
        means_eigvals.append(mean_eigvals)
        stds_eigvals.append(std_eigvals)

        # Calculate speedup
        speedup = mean_analytical / mean_eigvals

        print(
            f"{n:<12} {mean_analytical:>9.4f} ± {std_analytical:<7.4f}   "
            f"{mean_eigvals:>9.4f} ± {std_eigvals:<7.4f}   {speedup:>6.2f}x"
        )

    print("\nConclusion:")
    print("  Speedup > 1: eigvals approach is faster")
    print("  Speedup < 1: Analytical is faster")

    # Plot results
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Absolute times
    ax1.errorbar(
        batch_sizes,
        means_analytical,
        yerr=stds_analytical,
        marker="o",
        label="Analytical",
        capsize=5,
    )
    ax1.errorbar(
        batch_sizes,
        means_eigvals,
        yerr=stds_eigvals,
        marker="s",
        label="Via eigvals",
        capsize=5,
    )
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Batch Size")
    ax1.set_ylabel("Computation Time (ms)")
    ax1.set_title("Eigenvalue Calculation: Computation Time vs Batch Size")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Speedup
    speedups = np.array(means_analytical) / np.array(means_eigvals)
    ax2.plot(batch_sizes, speedups, marker="o", color="C2")
    ax2.axhline(y=1, color="k", linestyle="--", alpha=0.5, label="Equal performance")
    ax2.set_xscale("log")
    ax2.set_xlabel("Batch Size")
    ax2.set_yscale("log")
    ax2.set_ylabel("Speedup (analytical time / eigvals time)")
    ax2.set_title("Eigvals approach speedup over analytical solution")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("profiling/christoffel_eigvals.png", dpi=150)
    print("\nPlot saved to profiling/christoffel_eigvals.png")
    plt.show()


if __name__ == "__main__":
    main()
