import torch
from torch import nn
import torchvision.transforms as T

import utils
from agent.networks.encoder import Encoder

class Actor(nn.Module):
	def __init__(self, repr_dim, action_shape, hidden_dim):
		super().__init__()

		self._output_dim = action_shape[0]
		
		# TODO: Define the policy network
		# self.policy = None
		goal_dim = 2
		self.policy = nn.Sequential(
			nn.Linear(repr_dim + goal_dim, 2 * hidden_dim),
            nn.ReLU(),
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_shape[0]),
		)

		self.apply(utils.weight_init)

	# def forward(self, obs, std):
	# 	# TODO: Implement the forward pass
	# 	pass
	def forward(self, obs, goal, std):
		x = torch.cat([obs, goal], dim=-1)
		mu = torch.tanh(self.policy(x))
		std_tensor = torch.ones_like(mu) * std
		return utils.TruncatedNormal(mu, std_tensor)

class BCAgent:
	def __init__(self, obs_shape, action_shape, device, lr, hidden_dim, stddev_schedule, 
	      		 stddev_clip, use_tb, obs_type):
		self.device = device
		self.lr = lr
		self.stddev_schedule = stddev_schedule
		self.stddev_clip = stddev_clip
		self.use_tb = use_tb
		self.use_encoder = True if obs_type=='pixels' else False
		
		# actor parameters
		self._act_dim = action_shape[0]

		# TODO: Define the encoder (for pixels)
		if self.use_encoder:
			self.encoder = Encoder(obs_shape).to(device)
			repr_dim = self.encoder.repr_dim
		else:
			# TODO: Define the representation dimension for non-pixel observations
			repr_dim = obs_shape[0]

		# TODO: Define the actor
		# self.actor = None
		self.actor = Actor(repr_dim, action_shape, hidden_dim).to(device)

		# TODO: Define optimizers
		if self.use_encoder:
			self.encoder_opt = torch.optim.Adam(self.encoder.parameters(), lr=self.lr)
		self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.lr)

		# data augmentation
		if self.use_encoder:
			self.aug = utils.RandomShiftsAug(pad=4)

		self.train()

	def __repr__(self):
		return "gcbc"
	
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

	def act(self, obs, goal, step):
		# convert to tensor and add batch dimension
		obs = torch.as_tensor(obs, device=self.device).float().unsqueeze(0)
		goal = torch.as_tensor(goal, device=self.device).float().unsqueeze(0)

		stddev = utils.schedule(self.stddev_schedule, step)

		# # TODO: Compute action using the actor (and the encoder if pixels are used)
		# dist_action = None
		if self.use_encoder:
			obs = self.encoder(obs)
		dist_action = self.actor(obs, goal, stddev)

		action = dist_action.mean
		return action.cpu().numpy()[0]

	def update(self, expert_replay_iter, step):
		metrics = dict()

		batch = next(expert_replay_iter)
		obs, action, goal = utils.to_torch(batch, self.device)
		obs, action, goal = obs.float(), action.float(), goal.float()

		# augment
		if self.use_encoder:
			# TODO: Augment the observations and encode them (for pixels)
			# pass
			obs = self.aug(obs)
			obs = self.encoder(obs)

		stddev = utils.schedule(self.stddev_schedule, step)
		
		# TODO: Compute the actor loss using log_prob on output of the actor
		# actor_loss = None
		dist = self.actor(obs, goal, stddev)
		log_prob = dist.log_prob(action).sum(-1, keepdim=True)
		actor_loss = -log_prob.mean()

		# TODO: Update the actor (and encoder for pixels)	
		if self.use_encoder:
			self.encoder_opt.zero_grad(set_to_none=True)
		self.actor_opt.zero_grad(set_to_none=True)
		actor_loss.backward()
		if self.use_encoder:
			self.encoder_opt.step()
		self.actor_opt.step()	

		# log
		if self.use_tb:
			metrics['actor_loss'] = actor_loss.item()
		
		return metrics

	def save_snapshot(self):
		keys_to_save = ['actor']
		if self.use_encoder:
			keys_to_save += ['encoder']
		payload = {k: self.__dict__[k] for k in keys_to_save}
		return payload

	def load_snapshot(self, payload):
		for k, v in payload.items():
			self.__dict__[k] = v
