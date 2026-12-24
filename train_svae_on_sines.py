import torch
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import os

from svae_connection import SequentialConnectedVAE
from svae_connection_trainer import SequentialConnectedVAETrainer
from sine_dataset import SineDataset
from invariant import InvariantNet, InvariantNetTrainer
import helpers


# ------------
# I. SET-UP
# -----------

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
RNG = np.random.default_rng(SEED)

# Model hyperparameters
SENSORS = [0]
X_DIM = len(SENSORS)
MEMORY_DIM = 4
HIDDEN_DIM = 4
Z_DIM = 1

# Training hyperparameters
SEQUENCE_LEN = 250
BATCH_SIZE = 32
NUM_SAMPLES = 3
NUM_EPOCHS = 5              # 5 used originally, but 2 seems fine
LR = 1e-3
setting = 'value'
uses_connection = True

# Save where
connection = ''
if not uses_connection:
    connection = connection + 'noC'

dir = f'SVAE{connection} {setting} (M={MEMORY_DIM}, H={HIDDEN_DIM}, Z={Z_DIM})'
os.makedirs(dir, exist_ok=True)
checkpoint_path = os.path.join(dir, 'svae.pt')

# Initialize model and optimizer
sc_vae = SequentialConnectedVAE(
    x_dim=X_DIM,
    x_memory_dim=MEMORY_DIM,
    z_memory_dim=MEMORY_DIM,
    q_hidden_dim=HIDDEN_DIM,
    p_hidden_dim=HIDDEN_DIM,
    t_hidden_dim=HIDDEN_DIM,
    z_dim=Z_DIM
)

optimizer = torch.optim.Adam(
    params=sc_vae.parameters(),
    lr=LR
)

# Create datasets and loaders
train_ds = SineDataset(n_sequences=5000, T=SEQUENCE_LEN, seed=0, mode="train")
val_ds = SineDataset(n_sequences=1000, T=SEQUENCE_LEN, seed=1, mode="val")
test_ds = SineDataset(n_sequences=200, T=SEQUENCE_LEN, seed=2, mode="test")

TRAIN_LOADER = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
VAL_LOADER = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=True)

# Initialize trainer
trainer = SequentialConnectedVAETrainer(
    model=sc_vae,
    optimizer=optimizer,
    num_samples=NUM_SAMPLES,
    train_loader=TRAIN_LOADER,
    val_loader=VAL_LOADER,
    num_epochs=NUM_EPOCHS,
    checkpoint_path=checkpoint_path,
    setting=setting,
    uses_connection=uses_connection
)

# -------------------
# II. MAIN FUNCTIONS
# -------------------


def train_and_plot_loss():

    loss, _ = trainer.train()

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(loss, color='blue')
    ax.set_title('Training loss')
    ax.set_xlabel('Grad step')
    ax.set_ylabel('Loss')

    fig.savefig(
        os.path.join(dir, 'Loss.png'),
        dpi=150
    )

    plt.close(fig)


@torch.no_grad()
def get_states(obs_batch):

    """
    Given batch of trajectories [B, T, x_dim] or a single trajectory [T, x_dim],
    Returns batch of state lifts [B, T, state_dim] or [T, state_dim]
    """

    # Unsqueeze if single trajectory
    if len(obs_batch.shape) == 2:
        obs_batch = obs_batch.unsqueeze(0)

    # Transform to correct value/derivative mode
    x_in = trainer.transform_input(obs_batch)

    # Create lifts
    seq_dict = trainer.anomaly_step(x_in)
    state_batch = seq_dict["states"].squeeze(0)

    return state_batch


def latent_fig(
        sequence_idx,
        prefix
):

    # Seems to take about 15-25 time steps for state to warm up to dynamics

    # Extract sequences
    anom, clean, labels = test_ds[sequence_idx]         # [T=250, x_dim]

    # Obtain states
    states_anom = get_states(anom)
    states_clean = get_states(clean)

    # Graph only post-prefix
    fig, axes = helpers.latent_pca_fig(
        states_clean=states_clean[prefix:],
        states_anom=states_anom[prefix:]
    )

    return fig, axes


def make_graphs(
        seq_idxs,
        prefix,
        main_dir
):

    # Directory #1
    seq_dir = os.path.join(main_dir, 'Sequences')
    os.makedirs(seq_dir, exist_ok=True)

    # Directory #2
    latent_dir = os.path.join(main_dir, 'Latents')
    os.makedirs(latent_dir, exist_ok=True)

    for seq_idx in seq_idxs:

        # For Directory #1
        fig, _ = helpers.sequence_fig(
            sequence_idx=seq_idx,
            test_ds=test_ds,
            trainer=trainer
        )

        fig_title = f'Sequence {seq_idx}'
        fig.suptitle(fig_title, fontsize=16)

        fig_path = os.path.join(seq_dir, f'{fig_title}.png')
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)

        # For Directory #2
        fig, _ = latent_fig(
            sequence_idx=seq_idx,
            prefix=prefix
        )

        fig_title = f'Sequence {seq_idx}'
        fig.suptitle(fig_title, fontsize=16)

        fig_path = os.path.join(latent_dir, f'{fig_title}.png')
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)


# --------------
# III. RUN HERE
# --------------

sc_vae.eval()

# Train if needed, or load weights
if os.path.exists(checkpoint_path):
    trainer.load_checkpoint()
else:
    train_and_plot_loss()

fun_sequence_idxs = [3, 4, 5, 8, 9, 10, 11, 12]
prefix = 25


def fun():
    # Run on a fun collection of indices
    make_graphs(
        seq_idxs=fun_sequence_idxs,
        prefix=prefix,
        main_dir=dir
    )


# -----------------
# IV. Train invariant network
# -----------------

invariant_dim = 2
invariant_hidden_dim = 32
num_epochs_invar = 7
batch_size = 32
LR_INV = 1e-5

var_weight = 1e1
cov_weight = 1e6

checkpoint_path_invar = os.path.join(dir, 'invar.pt')

invar_net = InvariantNet(
    state_dim=sc_vae.state_dim,
    invariant_dim=invariant_dim,
    hidden_dim=invariant_hidden_dim
)
invar_optim = torch.optim.Adam(
    params=invar_net.parameters(),
    lr=LR_INV
)

# InvariantNetTrainer freezes the trained sVAE
# => construct only after sVAE training/loading is complete!
invar_trainer = InvariantNetTrainer(
    invariant_net=invar_net,
    invariant_net_optimizer=invar_optim,
    svae_trainer=trainer,
    checkpoint_path=checkpoint_path_invar,
    batch_size=batch_size,
    var_weight=var_weight,
    cov_weight=cov_weight
)

# Always re-train invariant network (it's quick)
loss, within, var, cov = invar_trainer.train(
    num_epochs=num_epochs_invar,
    warmup=prefix
)

loss_fig, _ = helpers.invariant_losses_fig(
    loss, within, var, cov
)

loss_fig.savefig(
    os.path.join(dir, 'Invariant loss.png'),
    dpi=150
)
plt.close(loss_fig)


# Plot distribution of a handful of clean trajectories
invar_net.eval()

with torch.no_grad():

    # Gather a number of batches
    obs_list = []
    for _ in range(5):
        obs_list.append(next(iter(TRAIN_LOADER)))              # [B, T, x_dim]
    obs_batch = torch.cat(obs_list)

    # Extract trajectory-level means, and graph
    state_batch = get_states(obs_batch)                         # [B, T, state_dim]
    invar_batch = invar_net(state_batch)                        # [B, T, 2]

    mean_batch = invar_batch.mean(dim=1).detach().numpy()       # [B, 2]
    std_batch = invar_batch.std(dim=1, unbiased=False).detach().numpy()         # [B, 2]

fig, ax = helpers.invariant_means_with_ellipses_fig(
    mean_batch,
    std_batch
)

fig.savefig(
    os.path.join(dir, f'{ax.get_title()}.png'),
    dpi=150
)
plt.close(fig)

# Additional diagnostics
centered = mean_batch - mean_batch.mean(axis=0)
cov = centered.T @ centered / len(mean_batch)

print("Covariance matrix:\n", cov)
print("Correlation matrix:\n", np.corrcoef(mean_batch.T))
print("Covariance eigenvalues:", np.linalg.eigvalsh(cov))


# Plot invariants for individual pairs of (clean, anomalous) trajectories
def make_invar_graphs(
        seq_idxs,
        prefix,
        main_dir
):

    invar_dir = os.path.join(main_dir, 'Invariants')
    os.makedirs(invar_dir, exist_ok=True)

    for seq_idx in seq_idxs:
        anom, clean, _ = test_ds[seq_idx]

        fig, _ = helpers.invariant_pair_fig(
            invar_net,
            states_clean=get_states(clean)[prefix:],
            states_anom=get_states(anom)[prefix:]
        )

        fig_title = f'Sequence {seq_idx} invariants'
        fig.suptitle(fig_title, fontsize=16)

        fig_path = os.path.join(invar_dir, f'{fig_title}.png')
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)


def fun_invar():
    make_invar_graphs(
        fun_sequence_idxs,
        prefix,
        dir
    )


fun_invar()


