import torch
import torch.nn as nn

import utils


class Critic(nn.Module):
    def __init__(self, repr_dim, action_shape, hidden_dim):
        super().__init__()

        self.Q = nn.Sequential(
            nn.Linear(repr_dim + action_shape[0], hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        # Initialize weights using the provided initialization utility.
        self.apply(utils.weight_init)

    def forward(self, obs, action):

        x = torch.cat([obs, action], dim=-1)
        Q_val = self.Q(x)
        return Q_val
