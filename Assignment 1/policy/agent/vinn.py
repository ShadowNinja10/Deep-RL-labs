import torch
from torch import nn
import torchvision.transforms as T
from torch.nn import functional as F
import torch.distributions as D

import utils
from agent.networks.encoder import Encoder
from agent.networks.kmeans_discretizer import KMeansDiscretizer

class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 0, size_average: bool = True):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.size_average = size_average

    def forward(self, input, target):
        """
        Args:
            input: (N, B), where B = number of bins
            target: (N, )
        """
        logpt = F.log_softmax(input, dim=-1)
        logpt = logpt.gather(1, target.view(-1, 1)).view(-1)
        pt = logpt.exp()
        loss = -1 * (1 - pt) ** self.gamma * logpt
        if self.size_average:
            return loss.mean()
        else:
            return loss.sum()

class Actor(nn.Module):
    def __init__(self, repr_dim, action_shape, hidden_dim, nbins):
        super().__init__()
        self._output_dim = action_shape[0]
        # Define a common trunk followed by two heads: one for bin logits and one for offset.
        self.trunk = nn.Sequential(
            nn.Linear(repr_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.bin_head = nn.Linear(hidden_dim, nbins)
        self.offset_head = nn.Linear(hidden_dim, action_shape[0])
        self.apply(utils.weight_init)

    def forward(self, obs, std, cluster_centers=None):
        # Obtain feature representation
        features = self.trunk(obs)
        # Produce logits for the discrete bins
        bin_logits = self.bin_head(features)
        # Produce a continuous offset (squashed by tanh)
        offset = torch.tanh(self.offset_head(features))
        return bin_logits, offset

class Agent:
    def __init__(self, obs_shape, action_shape, device, lr, hidden_dim, stddev_schedule, 
                 stddev_clip, use_tb, obs_type, nbins, kmeans_iters, offset_weight,
                 offset_loss_weight):
        self.device = device
        self.lr = lr
        self.stddev_schedule = stddev_schedule
        self.stddev_clip = stddev_clip
        self.use_tb = use_tb
        self.use_encoder = True if obs_type=='pixels' else False
        self.nbins = nbins
        self.kmeans_iters = kmeans_iters
        self.offset_weight = offset_weight
        self.offset_loss_weight = offset_loss_weight
        self._act_dim = action_shape[0]

        # Compute the demonstration-based cluster centers using k-means.
        self.discretizer = KMeansDiscretizer(num_bins=self.nbins, kmeans_iters=self.kmeans_iters)

        if self.use_encoder:
            self.encoder = Encoder(obs_shape).to(device)
            repr_dim = self.encoder.repr_dim
        else:
            # For non-pixel observations, we assume obs_shape[0] is the representation dimension.
            repr_dim = obs_shape[0]

        self.actor = Actor(repr_dim, action_shape, hidden_dim, nbins).to(device)
        self.criterion = FocalLoss(gamma=2.0)  # (Left for backward compatibility; not used now)
        if self.use_encoder:
            self.encoder_opt = torch.optim.Adam(self.encoder.parameters(), lr=self.lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.lr)
        if self.use_encoder:
            self.aug = utils.RandomShiftsAug(pad=4)
        self.train()

    def __repr__(self):
        return "bet"

    def train(self, training=True):
        self.training = training
        if training:
            if self.use_encoder:
                self.encoder.train(training)
            self.actor.train(training)
        else:
            if self.use_encoder:
                self.encoder.eval()
            self.actor.eval()

    def compute_action_bins(self, actions):
        # Compute nbins cluster centers using the k-means discretizer.
        actions = torch.as_tensor(actions, device=self.device).float()
        self.discretizer.fit(actions)
        self.cluster_centers = self.discretizer.bin_centers.float().to(self.device)
		
    def find_closest_cluster(self, actions) -> torch.Tensor:
        # (Original method: not used now.)
        dists = torch.cdist(actions, self.cluster_centers)  # (N, nbins)
        closest_cluster_center = dists.argmin(dim=1)
        return closest_cluster_center

    def act(self, obs, goal, step):
        # Convert observation and goal to tensors (goal is still passed for API compatibility)
        obs = torch.as_tensor(obs, device=self.device).float().unsqueeze(0)
        goal = torch.as_tensor(goal, device=self.device).float().unsqueeze(0)
		
        stddev = utils.schedule(self.stddev_schedule, step)
        bin_logits, offset = self.actor(obs, stddev, self.cluster_centers)
        # Instead of using argmax to select a bin index, we compute a softmax over the bin logits
        # and use it to form a weighted average of the cluster centers.
        weights = F.softmax(bin_logits, dim=-1)           # shape: (1, nbins)
        base_action = torch.matmul(weights, self.cluster_centers)  # shape: (1, action_dim)
        action = base_action + self.offset_weight * offset
        return action.cpu().numpy()[0]

    def update(self, expert_replay_iter, step):
        metrics = dict()
        batch = next(expert_replay_iter)
        obs, action, goal = utils.to_torch(batch, self.device)
        obs, action, goal = obs.float(), action.float(), goal.float()
		
        if self.use_encoder:
            obs = self.aug(obs)
            obs = self.encoder(obs)
			
        stddev = utils.schedule(self.stddev_schedule, step)
        bin_logits, offset = self.actor(obs, stddev, self.cluster_centers)
        # Instead of computing a discrete loss, we compute the MSE loss between the weighted average of cluster centers
        # (i.e. our base_action) and the expert action.
        weights = F.softmax(bin_logits, dim=-1)           # shape: (batch, nbins)
        base_action = torch.matmul(weights, self.cluster_centers)  # shape: (batch, action_dim)
        loss_action = F.mse_loss(base_action, action)
        offset_loss = F.mse_loss(offset, action - base_action)
        actor_loss = loss_action + self.offset_loss_weight * offset_loss
		
        if self.use_encoder:
            self.encoder_opt.zero_grad(set_to_none=True)
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        if self.use_encoder:
            self.encoder_opt.step()
        self.actor_opt.step()

        if self.use_tb:
            metrics['actor_loss'] = actor_loss.item()
            metrics['loss_action'] = loss_action.item()
            metrics['offset_loss'] = offset_loss.item() * self.offset_loss_weight
            metrics['logits_entropy'] = D.Categorical(logits=bin_logits).entropy().mean().item()

        return metrics

    def save_snapshot(self):
        keys_to_save = ['actor', 'cluster_centers']
        if self.use_encoder:
            keys_to_save += ['encoder']
        payload = {k: self.__dict__[k] for k in keys_to_save}
        return payload

    def load_snapshot(self, payload):
        for k, v in payload.items():
            self.__dict__[k] = v
        if self.use_encoder:
            self.encoder_opt = torch.optim.Adam(self.encoder.parameters(), lr=self.lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.lr)

# import torch
# from torch import nn
# import torchvision.transforms as T
# from torch.nn import functional as F
# import torch.distributions as D

# import utils
# from agent.networks.encoder import Encoder
# # We no longer use the KMeans discretizer:
# # from agent.networks.kmeans_discretizer import KMeansDiscretizer
# # Instead, we import our nearest neighbor functions:
# from agent.networks.nearest import weighted_average_action

# class FocalLoss(nn.Module):
#     def __init__(self, gamma: float = 0, size_average: bool = True):
#         super(FocalLoss, self).__init__()
#         self.gamma = gamma
#         self.size_average = size_average

#     def forward(self, input, target):
#         """
#         Args:
#             input: (N, B), where B = number of bins
#             target: (N, )
#         """
#         logpt = F.log_softmax(input, dim=-1)
#         logpt = logpt.gather(1, target.view(-1, 1)).view(-1)
#         pt = logpt.exp()
#         loss = -1 * (1 - pt) ** self.gamma * logpt
#         if self.size_average:
#             return loss.mean()
#         else:
#             return loss.sum()

# class Actor(nn.Module):
#     def __init__(self, repr_dim, action_shape, hidden_dim, nbins):
#         super().__init__()
#         self._output_dim = action_shape[0]
#         # Common trunk and two heads: one for producing a “bin‐like” output (here unused)
#         # and one for predicting an offset.
#         self.trunk = nn.Sequential(
#             nn.Linear(repr_dim, hidden_dim),
#             nn.ReLU(),
#             nn.Linear(hidden_dim, hidden_dim),
#             nn.ReLU()
#         )
#         self.bin_head = nn.Linear(hidden_dim, nbins)       # Will be ignored in NN selection.
#         self.offset_head = nn.Linear(hidden_dim, action_shape[0])
#         self.apply(utils.weight_init)

#     def forward(self, obs, std, dummy_db=None):
#         features = self.trunk(obs)
#         bin_logits = self.bin_head(features)
#         offset = torch.tanh(self.offset_head(features))
#         return bin_logits, offset

# class Agent:
#     def __init__(self, obs_shape, action_shape, device, lr, hidden_dim, stddev_schedule, 
#                  stddev_clip, use_tb, obs_type, nbins, kmeans_iters, offset_weight,
#                  offset_loss_weight):
#         self.device = device
#         self.lr = lr
#         self.stddev_schedule = stddev_schedule
#         self.stddev_clip = stddev_clip
#         self.use_tb = use_tb
#         self.use_encoder = True if obs_type=='pixels' else False
#         # For BC, bet uses nbins, but now we use NN so nbins becomes the number of NN candidates.
#         self.nbins = nbins  
#         self.offset_weight = offset_weight
#         self.offset_loss_weight = offset_loss_weight
#         self._act_dim = action_shape[0]
#         # Parameter: number of nearest neighbors to consider.
#         self.k_nn = nbins  # (We reuse nbins as the NN candidate count.)

#         if self.use_encoder:
#             self.encoder = Encoder(obs_shape).to(device)
#             repr_dim = self.encoder.repr_dim
#         else:
#             # For non-pixel observations, assume the representation dimension is obs_shape[0]
#             repr_dim = obs_shape[0]

#         self.actor = Actor(repr_dim, action_shape, hidden_dim, nbins).to(device)
#         self.criterion = FocalLoss(gamma=2.0)  # (Still kept for compatibility; not used in NN loss.)
#         if self.use_encoder:
#             self.encoder_opt = torch.optim.Adam(self.encoder.parameters(), lr=self.lr)
#         self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.lr)
#         if self.use_encoder:
#             self.aug = utils.RandomShiftsAug(pad=4)
#         self.train()
#         # We will build a demonstration database (NN database) later.
#         self.database_embeddings = None  # Tensor of shape (N, repr_dim)
#         self.database_actions = None       # Tensor of shape (N, action_dim)

#     def __repr__(self):
#         return "vinn_based_on_bet"

#     def train(self, training=True):
#         self.training = training
#         if training:
#             if self.use_encoder:
#                 self.encoder.train(training)
#             self.actor.train(training)
#         else:
#             if self.use_encoder:
#                 self.encoder.eval()
#             self.actor.eval()

#     def build_demonstration_database(self, demonstrations):
#         """
#         Build a nearest neighbor database from expert demonstrations.
#         Each demonstration should be a tuple: (obs, action, ...).
#         Here, we assume the observation is already a suitable representation or,
#         if using an encoder, it will be processed.
#         """
#         reps = []
#         actions = []
#         for demo in demonstrations:
#             obs, action = demo[0], demo[1]
#             obs_tensor = torch.as_tensor(obs, device=self.device).float().unsqueeze(0)
#             if self.use_encoder:
#                 with torch.no_grad():
#                     rep = self.encoder(obs_tensor)
#             else:
#                 rep = obs_tensor
#             reps.append(rep.squeeze(0))
#             actions.append(torch.tensor(action, device=self.device).float())
#         self.database_embeddings = torch.stack(reps)  # (N, repr_dim)
#         self.database_actions = torch.stack(actions)    # (N, action_dim)

#     def act(self, obs, goal, step):
#         # Process observation
#         obs = torch.as_tensor(obs, device=self.device).float().unsqueeze(0)
#         goal = torch.as_tensor(goal, device=self.device).float().unsqueeze(0)  # still for compatibility
#         stddev = utils.schedule(self.stddev_schedule, step)
#         if self.use_encoder:
#             obs_rep = self.encoder(obs)
#         else:
#             obs_rep = obs
#         # Obtain offset prediction from actor network (we ignore its bin_logits now)
#         bin_logits, offset = self.actor(obs, stddev, None)
#         # Now perform a nearest-neighbor lookup from the demonstration database.
#         if self.database_embeddings is None:
#             raise ValueError("Nearest neighbor database not built. Call build_demonstration_database() first.")
#         # Use the observation representation as the query.
#         with torch.no_grad():
#             # We use our weighted_average_action function from nearest.py.
#             sampled_action, weighted_avg_action = weighted_average_action(
#                 obs_rep.squeeze(0), self.database_embeddings, self.database_actions, k=self.k_nn)
#         # Combine the NN-based action with the learned offset.
#         final_action = weighted_avg_action + self.offset_weight * offset
#         return final_action.cpu().numpy()[0]

#     def update(self, expert_replay_iter, step):
#         metrics = dict()
#         batch = next(expert_replay_iter)
#         obs, action, goal = utils.to_torch(batch, self.device)
#         obs, action, goal = obs.float(), action.float(), goal.float()
#         if self.use_encoder:
#             obs = self.aug(obs)
#             obs = self.encoder(obs)
#         stddev = utils.schedule(self.stddev_schedule, step)
#         bin_logits, offset = self.actor(obs, stddev, None)
#         # For update loss, we compute the weighted average NN prediction (differentiable)
#         # Note: Here we simulate NN prediction by computing softmax over bin_logits
#         weights = F.softmax(bin_logits, dim=-1)  # shape: (batch, nbins)
#         # Instead of cluster centers, we use the NN database.
#         # For simplicity, we assume the NN prediction is the average of all demonstration actions weighted by a learned weight.
#         # (In practice, you could perform a differentiable k-NN lookup via attention.)
#         nn_prediction = torch.mean(self.database_actions, dim=0, keepdim=True)
#         base_action = nn_prediction  # This is a placeholder for a differentiable NN prediction.
#         loss_action = F.mse_loss(base_action, action)
#         offset_loss = F.mse_loss(offset, action - base_action)
#         actor_loss = loss_action + self.offset_loss_weight * offset_loss
#         if self.use_encoder:
#             self.encoder_opt.zero_grad(set_to_none=True)
#         self.actor_opt.zero_grad(set_to_none=True)
#         actor_loss.backward()
#         if self.use_encoder:
#             self.encoder_opt.step()
#         self.actor_opt.step()
#         if self.use_tb:
#             metrics['actor_loss'] = actor_loss.item()
#             metrics['loss_action'] = loss_action.item()
#             metrics['offset_loss'] = offset_loss.item() * self.offset_loss_weight
#             metrics['logits_entropy'] = D.Categorical(logits=bin_logits).entropy().mean().item()
#         return metrics

#     def save_snapshot(self):
#         keys_to_save = ['actor', 'database_embeddings', 'database_actions']
#         if self.use_encoder:
#             keys_to_save += ['encoder']
#         payload = {k: self.__dict__[k] for k in keys_to_save}
#         return payload

#     def load_snapshot(self, payload):
#         for k, v in payload.items():
#             self.__dict__[k] = v
#         if self.use_encoder:
#             self.encoder_opt = torch.optim.Adam(self.encoder.parameters(), lr=self.lr)
#         self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.lr)
