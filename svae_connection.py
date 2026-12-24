import torch
from torch import nn
from torch.distributions import Normal, Independent

import params


class SequentialConnectedVAE(nn.Module):
    def __init__(
            self,
            x_dim,
            z_dim,
            x_memory_dim,
            z_memory_dim,
            q_hidden_dim,
            p_hidden_dim,
            t_hidden_dim,
            epsilon=params.EPSILON
    ):

        super().__init__()

        self.x_dim = x_dim
        self.z_dim = z_dim
        self.epsilon = epsilon

        # GRU memory dims
        self.x_memory_dim = x_memory_dim
        self.z_memory_dim = z_memory_dim

        # Condition/QPT input dims
        self.state_dim = z_dim + z_memory_dim
        self.obs_hist_dim = x_dim + x_memory_dim

        # Activations
        self.relu = nn.ReLU()
        self.softplus = nn.Softplus()

        # -------
        # GRUs
        # -------

        self.observation_gru = nn.GRUCell(
            input_size=x_dim,
            hidden_size=x_memory_dim
        )

        self.latent_gru = nn.GRUCell(
            input_size=z_dim,
            hidden_size=z_memory_dim
        )

        # ---------
        # Inference network Q
        # ---------

        self.q_in_to_hidden = nn.Linear(
            in_features=self.obs_hist_dim + self.state_dim,
            out_features=q_hidden_dim
        )

        self.q_hidden_to_mu_z = nn.Linear(
            in_features=q_hidden_dim,
            out_features=z_dim
        )

        self.q_hidden_to_raw_sigma_z = nn.Linear(
            in_features=q_hidden_dim,
            out_features=1
        )  # isotropic Gaussian might be sufficient

        # --------
        # Observation network P
        # --------

        self.p_in_to_hidden = nn.Linear(
            in_features=self.state_dim,
            out_features=p_hidden_dim
        )

        self.p_hidden_to_mu_x = nn.Linear(
            in_features=p_hidden_dim,
            out_features=x_dim
        )

        self.p_hidden_to_raw_sigma_x = nn.Linear(
            in_features=p_hidden_dim,
            out_features=x_dim
        )  # diagonal Gaussian

        # --------------
        # Transition network T
        # ---------------

        self.t_in_to_hidden = nn.Linear(
            in_features=self.state_dim,
            out_features=t_hidden_dim
        )

        self.t_hidden_to_mu_z = nn.Linear(
            in_features=t_hidden_dim,
            out_features=z_dim
        )

        self.t_hidden_to_raw_sigma_z = nn.Linear(
            in_features=t_hidden_dim,
            out_features=z_dim
        )   # diagonal Gaussian

    def encode(
            self,
            x_t,        # [..., x_dim]
            e_prev,     # [..., x_memory_dim]
            z_prev,     # [..., z_dim],
            d_prev      # [..., z_memory_dim]
    ):
        """
        Approximate inference for the current latent.

        Inputs:
            x_t:        current observation
            e_prev:     observation memory through t-1
            z_prev:     previous stochastic latent z_{t-1}
            d_prev:     latent memory through t-1

        Returns:
            e_t:            updated observation memory
            posterior_t:    q_phi(z_t | x_t, e_{t-1}, z_{t-1}, d_{t-1})

        The inference network uses (x_t, e_{t-1}) directly.
        e_t is computed for use at the next timestep.
        """

        # Update observation history
        e_t = self.observation_gru(x_t, e_prev)

        # Build Q network
        inference_condition = torch.cat(
            [x_t, e_prev, z_prev, d_prev],
            dim=-1
        )
        h = self.q_in_to_hidden(inference_condition)
        h = self.relu(h)

        mu_z = self.q_hidden_to_mu_z(h)
        raw_sigma_z = self.q_hidden_to_raw_sigma_z(h)
        sigma_z = self.softplus(raw_sigma_z) + self.epsilon

        posterior_t = Independent(
            Normal(loc=mu_z, scale=sigma_z),
            1
        )

        return e_t, posterior_t

    def decode(
            self,
            z_t,        # [..., z_dim]
            d_prev,     # [..., z_memory_dim]
    ):
        """
        Generative observation model and latent memory update.

        Inputs:
            z_t:            current latent
            d_prev:         latent memory through t-1

        Returns:
            d_t:            updated latent memory
            likelihood_t:   p_theta(x_t | z_t, d_{t-1})

        The generative state is (z_t, d_{t-1}).
        d_t is computed for use at the next timestep.
        """

        # Update latent history
        d_t = self.latent_gru(z_t, d_prev)

        state = torch.cat(
            [z_t, d_prev],
            dim=-1
        )
        h = self.p_in_to_hidden(state)
        h = self.relu(h)

        # Build P network
        mu_x = self.p_hidden_to_mu_x(h)
        raw_sigma_x = self.p_hidden_to_raw_sigma_x(h)
        sigma_x = self.softplus(raw_sigma_x) + self.epsilon

        likelihood_t = Independent(
            Normal(loc=mu_x, scale=sigma_x),
            1
        )

        return d_t, likelihood_t

    def transition(
            self,
            z_prev,     # [..., z_dim]
            d_prev,     # [..., z_memory_dim]
            dt=params.DT
    ):

        """
        Generative transition prior for the stochastic latent.

        Inputs:
            z_prev:     previous latent z_{t-1}
            d_prev:     latent memory through t-1

        Returns:
            prior_t: t_nu(z_t | z_{t-1}, d_{t-1}),
            a Gaussian with
                mean = z_{t-1} + dt * mu_z
                std = sqrt(dt) * sigma_z

        RMK:
            Dynamics that follows the SDE
                dz = F_theta(z, d)dt + G_theta(z, d)dW_t
            discretizes as
                z_t =   z_{t-1}
                        + dt * F_theta(z_{t-1}, d_{t-1})
                        + sqrt(dt) * G_theta(z_{t-1}, d_{t-1}) * xi,          xi ~ N(0,I)
        """

        transition_condition = torch.cat(
            [z_prev, d_prev],
            dim=-1
        )
        h = self.t_in_to_hidden(transition_condition)
        h = self.relu(h)

        # Build T network
        mu_z = self.t_hidden_to_mu_z(h)
        raw_sigma_z = self.t_hidden_to_raw_sigma_z(h)

        # Residual connection helps implement 1st order state evolution
        mu = z_prev + dt * mu_z

        # Scale sigma by sqrt(dt)
        sigma = torch.sqrt(torch.as_tensor(dt)) * (
                self.softplus(raw_sigma_z) + self.epsilon
        )

        prior_t = Independent(
            Normal(loc=mu, scale=sigma),
            1
        )

        return prior_t

