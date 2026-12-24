import torch

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from matplotlib.colors import Normalize
from matplotlib.patches import Ellipse


import os


# -----------
# KL warmup
# -----------

def get_beta(
        max_beta,
        iteration,
        kl_warmup_steps
):

    return max_beta * min(1.0, iteration / kl_warmup_steps)


# ------------
# Graphing
# ------------

def sequence_fig(
        sequence_idx,
        test_ds,
        trainer
):

    sequence, sequence_clean, labels = test_ds[sequence_idx]    # [T=250, x_dim=1] tensors

    recon_dict = trainer.anomaly_step(
        x_in=sequence.unsqueeze(0)      # [1, 250, 1]
    )

    x_recon = recon_dict["x_recon"].squeeze(0)
    recon_nll = recon_dict["recon_nll"].squeeze(0)
    predict_nll = recon_dict["predict_nll"].squeeze(0)
    kl_score = recon_dict["kl_score"].squeeze(0)

    # Plot!
    fig, axes = plt.subplots(
        nrows=4,
        ncols=1,
        figsize=(12, 7),
        sharex=False,
        constrained_layout=True)
    axes = axes.ravel()

    # Plot 1: sequence and clean sequence
    # trick: graph true sequence first and clean second, so that anomaly shows up in red only
    axes[0].plot(sequence, color='red')
    axes[0].plot(sequence_clean, color='blue')
    axes[0].set_title('Sensor sequence (base in blue, anomaly in red)')

    # Plot 2: reconstruction
    axes[1].plot(sequence, color='green')
    axes[1].plot(x_recon, color='red', linestyle='--')
    axes[1].set_title(f'Reconstruction (red)')

    # Plot 3: recon_nll and kl, with separate y-axes
    ax1 = axes[-2]
    ax2 = ax1.twinx()

    ax1.plot(recon_nll, color='orange', label='Reconstruction NLL')
    ax2.plot(kl_score, color='blue', label='KL')

    ax1.set_ylabel('Reconstruction NLL', color='orange')
    ax2.set_ylabel('KL', color='blue')

    ax1.tick_params(axis='y', labelcolor='orange')
    ax2.tick_params(axis='y', labelcolor='blue')

    ax1.set_title('Reconstruction NLL and KL term')

    # Plot 4: predict_nll
    axes[-1].plot(predict_nll, color='red')
    axes[-1].set_title(f'Prediction NLL (aka MLE)')

    return fig, axes


def latent_pca_fig(
        states_clean,
        states_anom,
        pca=None
):
    """
    Compare clean and anomalous latent-state trajectories.

    states_clean: [T, s]
    states_anom:  [T, s]
    pca: optionally a previously fitted PCA model

    Returns the fitted PCA model.
    """

    def to_numpy(states):
        if hasattr(states, "detach"):
            return states.detach().cpu().numpy()
        return np.asarray(states)

    clean = to_numpy(states_clean)
    anom = to_numpy(states_anom)

    # Fit PCA on normal states only
    if pca is None:
        pca = PCA(n_components=2)
        coords_clean = pca.fit_transform(clean)
    else:
        coords_clean = pca.transform(clean)

    coords_anom = pca.transform(anom)

    # Common axis limits
    combined = np.vstack([coords_clean, coords_anom])
    margins = 0.05 * np.maximum(np.ptp(combined, axis=0), 1e-8)

    xlim = (
        combined[:, 0].min() - margins[0],
        combined[:, 0].max() + margins[0]
    )
    ylim = (
        combined[:, 1].min() - margins[1],
        combined[:, 1].max() + margins[1]
    )

    # Shared timestep color scale
    max_t = max(len(clean), len(anom)) - 1

    fig, axes = plt.subplots(
        1, 2, figsize=(13, 5.5),
        sharex=True, sharey=True
    )

    for ax, coords, title in zip(
        axes,
        [coords_clean, coords_anom],
        ["Clean trajectory", "Anomalous trajectory"]
    ):
        T = len(coords)

        ax.plot(
            coords[:, 0], coords[:, 1],
            color="gray", alpha=0.35, linewidth=1
        )

        sc = ax.scatter(
            coords[:, 0], coords[:, 1],
            c=np.arange(T),
            cmap="viridis",
            vmin=0,
            vmax=max(max_t, 1),
            s=12
        )

        ax.scatter(
            *coords[0],
            color="green",
            marker="o",
            s=75,
            label="Start"
        )

        ax.scatter(
            *coords[-1],
            color="red",
            marker="x",
            s=75,
            label="End"
        )

        ax.set_title(title)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.legend()

    fig.colorbar(
        sc, ax=axes,
        label="Timestep",
        shrink=0.85,
        pad=0.03
    )

    return fig, axes


def rolling_flatline_scores(x, window=20):

    """
    x: one-dimensional time series [T], e.g. anomaly score for a trajectory
    """

    x = np.asarray(x)

    # Smaller local variance = more flatline-like
    local_var = np.full(len(x), np.nan)
    derivative_energy = np.full(len(x), np.nan)

    dx = np.diff(x)

    for t in range(window - 1, len(x)):
        segment = x[t-window+1:t+1]
        local_var[t] = np.var(segment)

        segment_dx = dx[t-window:t]
        derivative_energy[t] = np.mean(segment_dx**2)

    return local_var, derivative_energy


def invariant_losses_fig(
        loss,
        within,
        var,
        cov
):
    """
    loss, within, var, cov: lists of length = num_epochs * num_batches
    """

    fig, axes = plt.subplots(
        2, 2,
        figsize=(10, 7),
        constrained_layout=True
    )

    # Top-left: total loss
    axes[0, 0].plot(loss)
    axes[0, 0].set_title("Total invariant loss")
    axes[0, 0].set_xlabel("Iteration")
    axes[0, 0].set_ylabel("Loss")

    # Top-right: within-trajectory constancy loss
    axes[0, 1].plot(within)
    axes[0, 1].set_title("Within-trajectory loss")
    axes[0, 1].set_xlabel("Iteration")
    axes[0, 1].set_ylabel("Loss")

    # Bottom-left: variance penalty
    axes[1, 0].plot(var)
    axes[1, 0].set_title("Variance penalty")
    axes[1, 0].set_xlabel("Iteration")
    axes[1, 0].set_ylabel("Loss")

    # Bottom-right: covariance penalty
    axes[1, 1].plot(cov)
    axes[1, 1].set_title("Off-diagonal covariance penalty")
    axes[1, 1].set_xlabel("Iteration")
    axes[1, 1].set_ylabel("Loss")

    fig.suptitle("Invariant network training losses", fontsize=16)

    return fig, axes


def invariant_means_with_ellipses_fig(
        means,              # [N, 2]
        stdevs,             # [N, 2]
        n_std=1.0
):
    """
    Plot trajectory-level invariant means in R^2, with an ellipse around each
    mean representing within-trajectory spread.

    ----------
    means : array-like, shape [N, 2]
        Mean invariant coordinates for each trajectory.

    stdevs : array-like, shape [N, 2]
        Standard deviations of invariant coordinates within each trajectory.
    """

    means = np.asarray(means)
    stdevs = np.asarray(stdevs)

    fig, ax = plt.subplots(figsize=(7, 6))

    # Draw ellipses first so points appear on top
    for (x, y), (sx, sy) in zip(means, stdevs):
        ellipse = Ellipse(
            xy=(x, y),
            width=2 * n_std * sx,
            height=2 * n_std * sy,
            angle=0.0,
            facecolor='orange',
            edgecolor='black',
            alpha=0.25,
            linewidth=1.0
        )
        ax.add_patch(ellipse)

    # Draw mean points
    ax.scatter(
        means[:, 0],
        means[:, 1],
        color='red',
        s=35,
        zorder=3
    )

    ax.set_xlabel("Invariant 1 mean")
    ax.set_ylabel("Invariant 2 mean")
    ax.set_title(f"Trajectory-mean invariants")

    fig.tight_layout()

    return fig, ax


@torch.no_grad()
def invariant_pair_fig(
        invariant_net,
        states_clean,
        states_anom
):
    """
    states_clean, states_anom: [T, s_dim]

    Returns:
        fig, axes  # axes has shape [2, 2]
    """

    invariant_net.eval()

    def get_invariants(states):
        if states.ndim == 3:
            states = states.squeeze(0)

        return invariant_net(states).numpy()

    clean = get_invariants(states_clean)  # [T_clean, 2]
    anom = get_invariants(states_anom)    # [T_anom, 2]

    T_clean = len(clean)
    T_anom = len(anom)

    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 9),
        constrained_layout=True
    )

    # ----------------------------
    # Row 1: invariant values
    # ----------------------------

    for j in range(2):

        ax = axes[0, j]

        # Plot anomalous first (become visible as deviations from clean)
        ax.plot(
            anom[:, j],
            color="red",
            label="Anomalous"
        )

        ax.plot(
            clean[:, j],
            color="green",
            label="Clean"
        )

        ax.set_title(f"Invariant {j + 1}")
        ax.set_xlabel("Timestep")
        ax.set_ylabel("Invariant value")
        ax.legend()

    # ----------------------------
    # Row 2: invariant-space paths
    # ----------------------------

    all_coords = np.vstack([clean, anom])

    margin = 0.05 * np.maximum(
        np.ptp(all_coords, axis=0), 1e-6
    )

    xlim = (
        all_coords[:, 0].min() - margin[0],
        all_coords[:, 0].max() + margin[0]
    )

    ylim = (
        all_coords[:, 1].min() - margin[1],
        all_coords[:, 1].max() + margin[1]
    )

    max_time = max(T_clean, T_anom) - 1
    norm = Normalize(vmin=0, vmax=max(max_time, 1))

    for ax, coords, title, cmap in [
        (axes[1, 0], clean, "Clean invariant path", "Greens"),
        (axes[1, 1], anom, "Anomalous invariant path", "Reds")
    ]:

        T = len(coords)

        ax.plot(
            coords[:, 0],
            coords[:, 1],
            color="gray",
            alpha=0.35,
            linewidth=1
        )

        sc = ax.scatter(
            coords[:, 0],
            coords[:, 1],
            c=np.arange(T),
            cmap=cmap,
            norm=norm,
            s=14
        )

        ax.scatter(
            *coords[0],
            color="black",
            marker="o",
            s=65,
            label="Start"
        )

        ax.scatter(
            *coords[-1],
            color="black",
            marker="x",
            s=65,
            label="End"
        )

        ax.set_title(title)
        ax.set_xlabel("Invariant 1")
        ax.set_ylabel("Invariant 2")

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("auto")

        ax.legend()

        fig.colorbar(sc, ax=ax, label="Timestep")

    return fig, axes


@torch.no_grad()
def invariant_means_fig(invariant_net, states_batch):
    """
    states_batch: [N, T, s_dim]
    """
    invariants = invariant_net(states_batch)  # [N, T, 2]

    means = invariants.mean(dim=1).cpu().numpy()

    fig, ax = plt.subplots(figsize=(6, 5))

    ax.scatter(
        means[:, 0],
        means[:, 1],
        s=12,
        alpha=0.5
    )

    ax.set_xlabel("Mean invariant 1")
    ax.set_ylabel("Mean invariant 2")
    ax.set_title("Invariant means across clean trajectories")

    return fig, ax



