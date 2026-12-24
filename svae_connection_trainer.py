import torch
from torch.distributions import kl_divergence, Normal, Independent
import numpy as np

import time
import math

import params
import helpers

seed = params.SEED
torch.manual_seed(seed)
np.random.seed(seed)
RNG = np.random.default_rng(seed)


class SequentialConnectedVAETrainer:
    def __init__(
            self,
            model,
            optimizer,
            num_samples,
            train_loader,
            val_loader,
            num_epochs,
            checkpoint_path,
            kl_warmup_steps=params.KL_WARMUP_STEPS,
            max_beta=params.MAX_BETA,
            setting='value',
            uses_connection=True
    ):

        # Model
        self.model = model
        self.checkpoint_path = checkpoint_path  # for both saving and loading
        self.uses_connection = uses_connection

        # Training
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.num_epochs = num_epochs
        self.num_samples = num_samples      # number independent latent lifts for approximating ELBO loss

        # Setting
        if setting == 'value' or setting == 'derivative':
            self.setting = setting
        else:
            raise ValueError(f'Unrecognized setting: {setting}')

        # KL warmup
        self.kl_warmup_steps = kl_warmup_steps
        self.max_beta = max_beta

    def initialize_memory(self, dim_list):

        """
        Builds
            z_prev          [*, z_dim]
            e_prev          [*, h]
            d_prev          [*, h]
        """

        z_prev = torch.zeros(*dim_list, self.model.z_dim)
        e_prev = torch.zeros(*dim_list, self.model.x_memory_dim)
        d_prev = torch.zeros(*dim_list, self.model.z_memory_dim)

        return z_prev, e_prev, d_prev

    def predict_nll(
            self,
            predict_log_prob        # [N, B, T]
    ):

        """
        Returns predict_nll [B, T]

        predict_nll[b, t]   = - log p_theta(x_t|past)
                            = - log E_{z_t ~ prior} [p_theta(x_t|z_t, past)
                            ~ - log(
                                (1/N) * sum_{i=1}^N p_theta(x_t|z_t^{i, prior}, past)
                                )
        Approximates an average over prior samples z_t
        """

        N = self.num_samples

        predict_nll = -(
                torch.logsumexp(predict_log_prob, dim=0)     # [B, T]
                - math.log(N)
        )

        return predict_nll

    def transform_input(
            self,
            x_batch     # [B, T, x_dim]
    ):

        """
        If setting = 'value', leaves x_batch alone
        If setting = 'derivative', returns tensor of pairwise differences
        """

        x_in = x_batch

        if self.setting == 'derivative':
            x_in = x_batch[:, 1:, :] - x_batch[:, :-1, :]       # [B, T-1, x_dim]

        return x_in

    def step(
            self,
            x_in,           # [B, T, x_dim]
            beta
    ):

        """
        Main step for training.

        Builds N independent latent lifts [T, z_dim] of each observed trajectory [T, x_dim]
        out of approximate posteriors sampled from Q network

        Returns:
            Avg loss [] over B, T
        """

        # Dimensions
        B, T, x_dim = x_in.shape
        N = self.num_samples
        z_dim = self.model.z_dim
        x_memory_dim = self.model.x_memory_dim
        z_memory_dim = self.model.z_memory_dim

        # PLACEHOLDER FROM PRIOR VERSION: Add noise to encoder input if needed
        x_encoder = x_in
        x_target = x_in     # evaluate NLLs on the original input

        # Initialize memory
        (
            z_prev,     # [N, B, z_dim]
            e_prev,     # [N, B, h]
            d_prev      # [N, B, h]
        ) = self.initialize_memory([N, B])

        # Accumulate loss over T time steps
        loss = 0.0

        for t in range(T):

            # ----------------
            # Encode batch @ t
            # ---------------

            # Copy x_t across the N independent lifts
            x_t = x_encoder[:, t, :]                        # [B, x_dim]
            x_t = x_t.unsqueeze(0).expand(N, -1, -1)        # [N, B, x_dim]

            # Flatten for the GRU cell
            x_flat = x_t.reshape(N*B, x_dim)
            e_flat = e_prev.reshape(N*B, x_memory_dim)
            d_flat = d_prev.reshape(N*B, z_memory_dim)
            z_flat = z_prev.reshape(N*B, z_dim)

            # Build inference distribution
            e_t, posterior_t = self.model.encode(
                x_t=x_flat,
                e_prev=e_flat,
                z_prev=z_flat,
                d_prev=d_flat
            )      # [N*B, ?]

            # --------
            # Transition from t-1
            # -------

            if self.uses_connection:

                prior_t = self.model.transition(
                    z_prev=z_flat,
                    d_prev=d_flat
                )

            # Ablation: replace transition network by a fixed standard normal
            else:

                loc = torch.zeros(N*B, z_dim)
                scale = torch.ones(N*B, z_dim)

                prior_t = Independent(
                    Normal(loc=loc, scale=scale),
                    1
                )       # event shape [N*B]

            # ----------
            # Decode batch @ t
            # ----------

            target_flat = (
                x_target[:, t, :]       # [B, x_dim]
                .unsqueeze(0)           # [1, B, x_dim]
                .expand(N, -1, -1)      # [N, B, x_dim]
                .reshape(N*B, x_dim)    # [N*B, x_dim]
            )

            # Build observation distribution
            z_t = posterior_t.rsample()           # [N*B, z_dim]
            d_t, likelihood_t = self.model.decode(
                z_t=z_t,
                d_prev=d_flat
            )         # [N*B, ?]

            # ------
            # Loss
            # ------

            nll_term = -likelihood_t.log_prob(target_flat)                  # [N*B]
            kl_term = kl_divergence(posterior_t, prior_t)                   # [N*B]

            loss = loss + (nll_term + beta * kl_term).mean()    # []

            # Update prev latent and memory tensors, preserving N distinct trajectories
            z_prev = z_t.reshape(N, B, z_dim)
            e_prev = e_t.reshape(N, B, x_memory_dim)
            d_prev = d_t.reshape(N, B, z_memory_dim)

        avg_loss = loss / T

        return avg_loss

    @torch.no_grad()
    def anomaly_step(
            self,
            x_in               # [B, T, x_dim]
    ):

        """
        Expanded version of the above step method, for evaluation/validation/graphing.

        Returns:
            Anomaly score dictionary of [B, T] tensors
        """

        self.model.eval()

        # Dimensions
        B, T, x_dim = x_in.shape
        N = self.num_samples
        z_dim = self.model.z_dim
        x_memory_dim = self.model.x_memory_dim
        z_memory_dim = self.model.z_memory_dim

        # For reconstruction and anomaly scoring
        x_recon = torch.zeros((N, B, T, x_dim))
        recon_nll = torch.zeros((N, B, T))
        kl_score = torch.zeros((N, B, T))
        predict_log_prob = torch.zeros((N, B, T))

        # From previous version: Add noise to encoder input if needed
        x_encoder = x_in
        x_target = x_in     # evaluate NLLs on the original input

        # Initialize memory
        (
            z_prev,     # [N, B, z_dim]
            e_prev,     # [N, B, h]
            d_prev      # [N, B, h]
        ) = self.initialize_memory([N, B])

        # Collect states
        states = []

        for t in range(T):

            # ----------------
            # Encode batch @ t
            # ---------------

            # Copy x_t across the N independent lifts
            x_t = x_encoder[:, t, :]                        # [B, x_dim]
            x_t = x_t.unsqueeze(0).expand(N, -1, -1)        # [N, B, x_dim]

            # Flatten for the GRU cell
            x_flat = x_t.reshape(N*B, x_dim)
            e_flat = e_prev.reshape(N*B, x_memory_dim)
            d_flat = d_prev.reshape(N*B, z_memory_dim)
            z_flat = z_prev.reshape(N*B, z_dim)

            # Build inference distribution
            e_t, posterior_t = self.model.encode(
                x_t=x_flat,
                e_prev=e_flat,
                z_prev=z_flat,
                d_prev=d_flat
            )      # [N*B, ?]

            # --------
            # Transition from t-1
            # -------

            if self.uses_connection:

                prior_t = self.model.transition(
                    z_prev=z_flat,
                    d_prev=d_flat
                )

            # Ablation: replace transition network by a fixed standard normal
            else:

                loc = torch.zeros(N*B, z_dim)
                scale = torch.ones(N*B, z_dim)

                prior_t = Independent(
                    Normal(loc=loc, scale=scale),
                    1
                )       # event shape [N*B]

            # ----------
            # Decode batch @ t
            # ----------

            target_flat = (
                x_target[:, t, :]       # [B, x_dim]
                .unsqueeze(0)           # [1, B, x_dim]
                .expand(N, -1, -1)      # [N, B, x_dim]
                .reshape(N*B, x_dim)    # [N*B, x_dim]
            )

            # Build observation distribution
            z_t = posterior_t.sample()           # [N*B, z_dim]
            d_t, likelihood_t = self.model.decode(
                z_t=z_t,
                d_prev=d_flat
            )         # [N*B, ?]

            # Record state from t
            state = torch.cat(
                [z_t.reshape(N, B, z_dim), d_prev],
                dim=-1
            )       # [N, B, state_dim]
            states.append(
                state.mean(0)           # [B, state_dim]
            )

            # ------------
            # Anomaly scores
            # ------------

            nll_term = -likelihood_t.log_prob(target_flat)                  # [N*B]
            kl_term = kl_divergence(posterior_t, prior_t)                   # [N*B]

            # Predict current observation from prior (not using the actual x_t)
            # Each sampled history gets one latent prior sample

            z_prior_flat = prior_t.sample()           # [N*B, z_dim]

            _, predict_obs_t = self.model.decode(
                z_t=z_prior_flat,
                d_prev=d_flat.detach()          # no gradients should flow through d here
            )

            predict_log_prob[:, :, t] = (
                predict_obs_t.log_prob(target_flat).reshape(N, B)  # [N, B]
            )

            x_recon[:, :, t, :] = (
                likelihood_t.mean.detach().reshape(N, B, x_dim)        # [N, B, x_dim] greedy decoding
            )

            recon_nll[:, :, t] = nll_term.detach().reshape(N, B)
            kl_score[:, :, t] = kl_term.detach().reshape(N, B)

            # Update prev latent and memory tensors, preserving N distinct trajectories
            z_prev = z_t.reshape(N, B, z_dim)
            e_prev = e_t.reshape(N, B, x_memory_dim)
            d_prev = d_t.reshape(N, B, z_memory_dim)

        # Average over N samples, and append states (already averaged)
        recon_dict = {
            "x_recon": x_recon.mean(dim=0),                     # [B, T, x_dim]
            "recon_nll": recon_nll.mean(dim=0),                 # [B, T]
            "kl_score": kl_score.mean(dim=0),                   # [B, T]
            "predict_nll": self.predict_nll(predict_log_prob),  # [B, T]
            "states": torch.stack(states, dim=1)                # [B, T, z_dim + z_hidden_dim]
        }

        return recon_dict

    def train(self):

        self.model.train()

        start_time = time.time()

        losses = []
        val_losses = []
        iteration = 0

        best_val = float("inf")
        bad_epochs = 0
        patience = 10
        min_delta = 1e-3

        for epoch in range(1, self.num_epochs + 1):

            print(f'Beginning epoch {epoch}...')

            # ---------
            # Process batches
            # ---------

            for x_batch in self.train_loader:

                # Loss
                x_in = self.transform_input(x_batch)

                beta = helpers.get_beta(
                    max_beta=self.max_beta,
                    iteration=iteration,
                    kl_warmup_steps=self.kl_warmup_steps
                )

                loss = self.step(
                    x_in=x_in,
                    beta=beta
                )

                # Backpropagation
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    params.GRAD_CLIP
                )
                self.optimizer.step()

                # Record
                loss_item = loss.item()
                losses.append(loss_item)

                if iteration % params.PRINT_EVERY == 0:
                    print(f'Avg loss for gradient step {iteration}: {loss_item:.4f}')
                    current_time = time.time()
                    print(f'Time elapsed: {current_time - start_time} seconds')

                iteration += 1

            # ----------------
            # Early stopping
            # -----------------

            val_loss = self.get_validation_loss()

            if best_val - val_loss > min_delta:
                best_val = val_loss
                bad_epochs = 0
                self.save_checkpoint()
            else:
                bad_epochs += 1

            if bad_epochs >= patience:
                break

            val_losses.append(val_loss)

        # After training, load model with the best weights
        self.load_checkpoint()

        return losses, val_losses

    @torch.no_grad()
    def get_validation_loss(self):

        losses = []

        self.model.eval()

        for x_batch in self.val_loader:

            x_in = self.transform_input(x_batch)

            loss = self.step(
                x_in=x_in,
                beta=self.max_beta
            )

            losses.append(loss.item())

        self.model.train()

        val_loss = sum(losses) / len(losses)

        return val_loss

    def save_checkpoint(self):

        torch.save(
            {
                'model': self.model.state_dict(),
                'optimizer': self.optimizer.state_dict()
            },
            self.checkpoint_path
        )

    def load_checkpoint(self):

        checkpoint_dict = torch.load(self.checkpoint_path)

        self.model.load_state_dict(
            checkpoint_dict['model']
        )
        self.optimizer.load_state_dict(
            checkpoint_dict['optimizer']
        )
