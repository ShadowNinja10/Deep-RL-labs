import torch.nn as nn
import utils
import torch


class Encoder(nn.Module):
    def __init__(self, obs_shape):
        super().__init__()

        assert len(obs_shape) == 3
        self.repr_dim = 512

        # TODO: Define convnet with activation layers
        # self.convnet = None
        self.convnet = nn.Sequential(
            nn.Conv2d(in_channels=obs_shape[0], out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten()
        )

        # # TODO: Define linear layer to map convnet output to representation dimension
        # self.linear = None

        with torch.no_grad():
            dummy_input = torch.zeros(1, *obs_shape)
            conv_out_size = self.convnet(dummy_input).shape[1]

        # Define linear layer to map convnet output to representation dimension
        self.linear = nn.Linear(conv_out_size, self.repr_dim)

        self.apply(utils.weight_init)

    def forward(self, obs):
        obs = obs - 0.5
        # TODO: Forward pass using obs as input
        # h = None
        h = self.convnet(obs)
        h = self.linear(h)

        return h
