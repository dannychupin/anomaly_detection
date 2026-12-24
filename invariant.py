import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

"""
Lightweight invariant function I: S --> R^k
that makes use of latent state space representation S
"""


class InvariantNet(nn.Module):

    def __init__(
            self,
            state_dim,
            invariant_dim,
            hidden_dim
    ):

        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, invariant_dim)
        )

    def forward(self, state):
        return self.net(state)


class InvariantNetTrainer:

    def __init__(
            self,
            invariant_net,
            invariant_net_optimizer,
            svae_trainer,
            checkpoint_path,
            batch_size,
            var_weight,
            cov_weight
    ):

        self.invariant_net = invariant_net
        self.invariant_net_optimizer = invariant_net_optimizer
        self.checkpoint_path = checkpoint_path
        self.var_weight = var_weight
        self.cov_weight = cov_weight

        # Freeze svae
        svae = svae_trainer.model
        svae.eval()
        for param in svae.parameters():
            param.requires_grad = False

        # Precompute all states in the training data
        states_train = []

        for x_batch in svae_trainer.train_loader:
            states_batch = svae_trainer.anomaly_step(x_batch)["states"]         # [B, T, s_dim]
            states_train.append(states_batch)

        states_train = torch.cat(states_train, dim=0).detach()                  # [N, T, s_dim]
        states_train = TensorDataset(states_train)

        self.train_loader = DataLoader(
            states_train,
            batch_size=batch_size,
            shuffle=True,
            drop_last=True
        )

    def invariant_loss(
            self,
            invariants
    ):

        B, T, k = invariants.shape

        # Trajectory means
        means = invariants.mean(dim=1)      # [B, k]

        # Conservation
        loss_within = (
                (invariants - means[:, None, :]) ** 2
        ).mean()

        # Between-trajectory covariance
        centered = means - means.mean(dim=0)
        cov = centered.T @ centered / B

        # Enforce approximately identity covariance. Break up into diag and off-diag contributions
        factor = 1.0
        scaled_identity = factor * torch.eye(k)
        difference = cov - scaled_identity
        diag = torch.diag(torch.diagonal(difference))
        off_diag = difference - diag

        print(diag)
        print(off_diag)

        loss_var = self.var_weight * (diag ** 2).sum() / k
        loss_cov = self.cov_weight * (off_diag ** 2).sum() / (k * (k-1))

        loss = loss_within + loss_var + loss_cov

        return loss, {
            "within": loss_within.detach(),
            "var": loss_var.detach(),
            "cov": loss_cov.detach()
        }

    def train(
            self,
            num_epochs,
            warmup
    ):

        losses = []
        within = []
        var = []
        cov = []

        self.invariant_net.train()

        for epoch in range(num_epochs):

            print(f'Epoch {epoch}...')

            for (state_batch,) in self.train_loader:            # batch of full trajectories [B, T, s_dim]

                invariant_batch = self.invariant_net(
                    state_batch[:, warmup:, :]
                )
                loss, loss_dict = self.invariant_loss(invariant_batch)

                self.invariant_net_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self.invariant_net_optimizer.step()

                loss_item = loss.detach()
                print(f'loss is {loss_item}')

                losses.append(loss_item)
                within.append(loss_dict["within"])
                var.append(loss_dict["var"])
                cov.append(loss_dict["cov"])

            # Save after each epoch
            self.save_checkpoint()

        return losses, within, var, cov

    def save_checkpoint(self):

        torch.save(
            {
                'model': self.invariant_net.state_dict(),
                'optimizer': self.invariant_net_optimizer.state_dict()
            },
            self.checkpoint_path
        )

    def load_checkpoint(self):

        checkpoint_dict = torch.load(self.checkpoint_path)

        self.invariant_net.load_state_dict(
            checkpoint_dict['model']
        )
        self.invariant_net_optimizer.load_state_dict(
            checkpoint_dict['optimizer']
        )

