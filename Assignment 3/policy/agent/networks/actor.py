import torch
from torch import nn
import utils
import torch.nn.functional as F
from torch.distributions import Normal, TransformedDistribution, TanhTransform

class Actor(nn.Module):
    def __init__(self, repr_dim, action_shape, hidden_dim):
        super().__init__()
        self.policy = nn.Sequential(
            nn.Linear(repr_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_shape[0]),
            nn.Tanh()
        )

        self.apply(utils.weight_init)

    def forward(self, obs, std):
        mu = self.policy(obs)
        std = torch.ones_like(mu) * std
        dist = utils.TruncatedNormal(mu, std)
        return dist




class CustomNormal(TransformedDistribution):
    def __init__(self, loc, scale):
        self.loc = loc
        self.scale = scale
        base_dist = Normal(loc, scale)
        transforms = [TanhTransform(cache_size=1)]
        super().__init__(base_dist, transforms)
    
    @property
    def mean(self):
        return torch.tanh(self.loc)
    
    def entropy(self):
        base_entropy = self.base_dist.entropy()
        base_entropy = base_entropy.sum(dim=-1)
        u = self.loc  
        correction = 2 * (torch.log(torch.tensor(2.0, device=u.device)) - u - F.softplus(-2 * u))
        correction = correction.sum(dim=-1)
        return base_entropy - correction

    

class Actor_SAC(nn.Module):
    def __init__(self, repr_dim, action_shape, hidden_dim):
        super().__init__()
        self.policy = nn.Sequential(
            nn.Linear(repr_dim, 2*hidden_dim),
            nn.ReLU(),
            nn.Linear(2*hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_shape[0] * 2)
        )
        self.apply(utils.weight_init)

    def forward(self, obs):
        x = self.policy(obs)
        mu, log_std = torch.chunk(x, 2, dim=-1)
        log_std = torch.clamp(log_std, min=-20, max=2)
        std = log_std.exp()
        dist = CustomNormal(mu, std)
        return dist