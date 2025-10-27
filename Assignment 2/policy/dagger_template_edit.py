"""
[CSCI-GA 3033-090] Special Topics: Deep Decision Making & Reinforcement Learning

Homework - 2, DAgger
Deadline: March 8, 2024 11:59 PM.

Complete the code template provided in dagger.py, with the right 
code in every TODO section, to implement DAgger. Attach the completed 
file in your submission.
"""
import tqdm
from tqdm import tqdm,trange

import hydra
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import numpy as np

import gym
import particle_envs

from utils import weight_init, ExpertBuffer
from video import VideoRecorder

from matplotlib import pyplot as plt

class Actor(nn.Module):
	def __init__(self, input_dim, action_dim, hidden_dim):
		super(Actor, self).__init__()
		# TODO define your own network

		self.fc1 = nn.Linear(input_dim, hidden_dim)
		self.fc2 = nn.Linear(hidden_dim, hidden_dim)
		self.fc3 = nn.Linear(hidden_dim, action_dim)
		
		# Initialize weights.
		# self.apply(weight_init)

		self.apply(weight_init)

	def forward(self, obs, goal):
		# TODO pass it forward through your network.
		x = torch.cat([obs, goal], dim=-1)
		x = F.relu(self.fc1(x))
		x = F.relu(self.fc2(x))
		# Use tanh so that output actions are in (-1, 1)
		x = torch.tanh(self.fc3(x))
		return x
		# return obs


# def initialize_model_and_optim(cfg):
# 	# TODO write a function that creates a model and associated optimizer
# 	# given the config object.
# 	input_dim = cfg.obs_dim + cfg.goal_dim
# 	model = Actor(input_dim, cfg.action_dim, cfg.hidden_dim)
# 	optimizer = optim.Adam(model.parameters(), lr=cfg.lr)
# 	return model.to(cfg.device), optimizer
	# pass

def initialize_model_and_optim(cfg):
    # If goal_dim is not provided in the config, assume it's equal to obs_dim.
    goal_dim = cfg.goal_dim if "goal_dim" in cfg else cfg.obs_dim
    input_dim = cfg.obs_dim + goal_dim
    model = Actor(input_dim, cfg.action_dim, cfg.hidden_dim)
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr)
    return model.to(cfg.device), optimizer


class Workspace:
	def __init__(self, cfg):
		self._work_dir = os.getcwd()
		print(f'workspace: {self._work_dir}')

		self.cfg = cfg

		self.device = torch.device(cfg.device)
		self.train_env = gym.make('particle-v0', height=cfg.height, width=cfg.width, step_size=cfg.step_size, reward_type='dense')
		self.eval_env = gym.make('particle-v0', height=cfg.height, width=cfg.width, step_size=cfg.step_size, reward_type='dense')

		self.expert_buffer = ExpertBuffer(cfg.experience_buffer_len, 
										  self.train_env.observation_space.shape,
										  self.train_env.action_space.shape)
		
		self.model, self.optimizer = initialize_model_and_optim(cfg)

		# TODO: define a loss function
		# self.loss_function = None
		self.loss_function = nn.MSELoss()

		# init video recorder
		self.video_recorder = VideoRecorder(self._work_dir)
		self.expert_query_prob = cfg.expert_query_prob_init

		self.expert_queries = []
		self.success_rates = []	
		
	def eval(self, ep_num):
		# A function that evaluates the 
		# Set the DAgger model to evaluation
		self.model.eval()

		avg_eval_reward = 0.
		avg_episode_length = 0.
		successes = 0
		for ep in range(self.cfg.num_eval_episodes):
			eval_reward = 0.
			ep_length = 0.
			obs_np = self.eval_env.reset(reset_goal=True)
			goal_np = self.eval_env.goal
			if ep == 0:
				self.video_recorder.init(self.eval_env, enabled=True)
			# Need to be moved to torch from numpy first
			obs = torch.from_numpy(obs_np).float().to(self.device).unsqueeze(0)
			goal = torch.from_numpy(goal_np).float().to(self.device).unsqueeze(0)
			with torch.no_grad():
				action = self.model(obs, goal)
			done = False
			while not done:
				# Need to be moved to numpy from torch
				action = action.squeeze().detach().cpu().numpy()
				obs, reward, done, info = self.eval_env.step(action)
				self.video_recorder.record(self.eval_env)
				obs = torch.from_numpy(obs).float().to(self.device).unsqueeze(0)
				with torch.no_grad():
					action = self.model(obs, goal)
				eval_reward += reward
				ep_length += 1.
			avg_eval_reward += eval_reward
			avg_episode_length += ep_length
			if info['is_success']:
				successes += 1
		avg_eval_reward /= self.cfg.num_eval_episodes
		avg_episode_length /= self.cfg.num_eval_episodes
		success_rate = successes / self.cfg.num_eval_episodes
		self.video_recorder.save(f'eval_{ep_num}.mp4')
		return avg_eval_reward, avg_episode_length, success_rate


	def model_training_step(self):
		# A function that optimizes the model self.model using the optimizer 
		# self.optimizer using the experience  stored in self.expert_buffer.
		# Number of optimization step should be self.cfg.num_training_steps.

		# Set the model to training.
		self.model.train()
		# For num training steps, sample data from the training data.
		avg_loss = 0.
		iterable = trange(self.cfg.num_training_steps)
		for _ in iterable:
			# TODO write the training code.
			obs_batch, goal_batch, action_batch = self.expert_buffer.sample(self.cfg.batch_size)
			# Convert batches from numpy to torch tensors.
			obs_batch = torch.from_numpy(obs_batch).float().to(self.device)
			goal_batch = torch.from_numpy(goal_batch).float().to(self.device)
			action_batch = torch.from_numpy(action_batch).float().to(self.device)
			
			# Forward pass.
			pred_action = self.model(obs_batch, goal_batch)
			loss = self.loss_function(pred_action, action_batch)
			
			# Backward and optimize.
			self.optimizer.zero_grad()
			loss.backward()
			self.optimizer.step()

			avg_loss += loss.item()
		avg_loss /= self.cfg.num_training_steps
		return avg_loss

	def get_expert_query_probability(self, ep_num):
		"""
		Returns the probability of querying the expert at the current episode number (ep_num).
		Phase 1: full queries
		Phase 2: decaying
		Phase 3: small fixed prob
		"""
		# Phase 1
		# print(cfg.phase1_episodes)
		if ep_num < self.cfg.phase1_episodes:
			return 1.0

		# Phase 2
		elif ep_num < self.cfg.phase2_episodes:
			# number of episodes in phase2 so far
			phase2_prog = ep_num - self.cfg.phase1_episodes
			# decaying schedule
			prob = self.cfg.phase2_query_prob_init * (self.cfg.phase2_query_prob_decay ** phase2_prog)
			return prob

		# Phase 3
		else:
			return self.cfg.phase3_query_prob


# 	def run(self):
# 		train_loss, eval_reward, episode_length = None, 0, 0
# 		iterable = tqdm.trange(self.cfg.total_training_episodes)
# 		for ep_num in iterable:
# 			iterable.set_description('Collecting exp')
# 			# Set the DAGGER model to evaluation
# 			self.model.eval()
# 			ep_train_reward = 0.
# 			ep_length = 0.

# 			obs_np = self.train_env.reset(reset_goal=True)
# # (Do not normalize the goal before querying the expert!)
# 			goal_np = self.train_env.goal
# 			expert_action = self.train_env.get_expert_action()  # Immediately after reset!
# 			self.expert_buffer.insert(obs_np, goal_np, expert_action)

# 			done = False
# 			obs = obs_np
# 			while not done:
# 				# Convert observation and goal for the model.
# 				obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)
# 				# If you need to normalize the goal for the model, do it here:
# 				norm_goal = torch.from_numpy(goal_np / np.array([self.train_env.height, self.train_env.width])).float().unsqueeze(0).to(self.device)
				
# 				with torch.no_grad():
# 					action_tensor = self.model(obs_tensor, norm_goal)
# 				action = action_tensor.squeeze().detach().cpu().numpy()
				
# 				# Take a step in the environment.
# 				obs_np, reward, done, info = self.train_env.step(action)
# 				ep_train_reward += reward
# 				ep_length += 1.
				
# 				# Immediately after stepping, query the expert:
# 				expert_action = self.train_env.get_expert_action()  # Must be called right after step()
# 				self.expert_buffer.insert(obs_np, goal_np, expert_action)
				
# 				obs = obs_np

# 			# TODO write the training loop.
# 			# 1. Roll out your current model on the environment.
# 			# 2. On each step, after calling either env.reset() or env.step(), call 
# 			#    env.get_expert_action() to get the expert action for the current 
# 			#    state of the environment.
# 			# 3. Store that observation alongside the expert action in the buffer.
# 			# 4. When you are training, use the stored obs and expert action.

# 			# Hints:
# 			# 1. You will need to convert your obs to a torch tensor before passing it
# 			#    into the model.
# 			# 2. You will need to convert your action predicted by the model to a numpy
# 			#    array before passing it to the environment.
# 			# 3. Make sure the actions from your model are always in the (-1, 1) range.
# 			# 4. Both the environment observation and the expert action needs to be a
# 			#    numpy array before being added to the environment.
			
# 			# TODO training loop here.
			

# 			train_reward = ep_train_reward
# 			train_episode_length = ep_length

# 			if (ep_num+1) % self.cfg.train_every == 0:
# 				# Reinitialize model every time we are training
# 				iterable.set_description('Training model')
# 				# TODO train the model and set train_loss to the appropriate value.
# 				# Hint: in the DAgger algorithm, when do we initialize a new model?
# 				self.model, self.optimizer = initialize_model_and_optim(self.cfg)
# 				train_loss = self.model_training_step()
				

# 			if ep_num % self.cfg.eval_every == 0:
# 				# Evaluation loop
# 				iterable.set_description('Evaluating model')
# 				eval_reward, episode_length, success_rate = self.eval(ep_num)

# 			iterable.set_postfix({
# 				'Train loss': train_loss,
# 				'Train reward': train_reward,
# 				'Eval reward': eval_reward
			# })

	# def run(self):
	# 	# Lists to store logs for plotting later
	# 	expert_queries = []
	# 	success_rates = []

	# 	train_loss, eval_reward = None, 0
	# 	iterable = trange(self.cfg.total_training_episodes)
	# 	for ep_num in iterable:
	# 		iterable.set_description('Collecting exp')
	# 		self.model.eval()
	# 		ep_train_reward = 0.
	# 		ep_length = 0.

	# 		# Reset environment and immediately query expert
	# 		obs_np = self.train_env.reset(reset_goal=True)
	# 		goal_np = self.train_env.goal
	# 		# expert_action = self.train_env.get_expert_action()  # Immediately after reset
	# 		# self.expert_buffer.insert(obs_np, goal_np, expert_action)

	# 		if np.random.rand() < self.expert_query_prob:
	# 			expert_action = self.train_env.get_expert_action()
	# 			self.expert_buffer.insert(obs_np, goal_np, expert_action)

	# 		done = False
	# 		obs = obs_np
	# 		while not done:
	# 			obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)
	# 			# Normalize goal for the model if needed (expert queried with raw goal)
	# 			norm_goal = torch.from_numpy(goal_np / np.array([self.train_env.height, self.train_env.width])).float().unsqueeze(0).to(self.device)
	# 			with torch.no_grad():
	# 				action_tensor = self.model(obs_tensor, norm_goal)
	# 			action = action_tensor.squeeze().detach().cpu().numpy()
				
	# 			obs_np, reward, done, info = self.train_env.step(action)
	# 			ep_train_reward += reward
	# 			ep_length += 1.
				
	# 			# Immediately query the expert after stepping
	# 			if np.random.rand() < self.expert_query_prob:
	# 				expert_action = self.train_env.get_expert_action()
	# 				self.expert_buffer.insert(obs_np, goal_np, expert_action)
	# 			# expert_action = self.train_env.get_expert_action()
	# 			# self.expert_buffer.insert(obs_np, goal_np, expert_action)
				
	# 			obs = obs_np

	# 		# Every train_every episodes, retrain the model.
	# 		if (ep_num + 1) % self.cfg.train_every == 0:
	# 			iterable.set_description('Training model')
	# 			self.model, self.optimizer = initialize_model_and_optim(self.cfg)
	# 			train_loss = self.model_training_step()

	# 		# Every eval_every episodes, evaluate the model.
	# 		if ep_num % self.cfg.eval_every == 0:
	# 			iterable.set_description('Evaluating model')
	# 			eval_reward, episode_length, success_rate = self.eval(ep_num)
				
	# 			# Log the number of expert queries and the success rate.
	# 			expert_queries.append(self.train_env.expert_calls)
	# 			success_rates.append(success_rate)
	# 			tqdm.write(f"Expert queries: {self.train_env.expert_calls}, Success Rate: {success_rate}")

	# 		self.expert_query_prob *= self.cfg.expert_query_prob_decay
	# 		iterable.set_postfix({
	# 			'Train loss': train_loss,
	# 			'Train reward': ep_train_reward,
	# 			'Eval reward': eval_reward
	# 		})

	# 	# After training, create a plot.
	# 	import matplotlib.pyplot as plt
	# 	plt.figure(figsize=(8, 6))
	# 	plt.plot(expert_queries, success_rates, marker='o', linestyle='-', linewidth=2)
	# 	plt.xlabel("Number of Expert Queries")
	# 	plt.ylabel("Success Rate")
	# 	plt.title("Success Rate vs. Number of Expert Queries")
	# 	plt.grid(True)
	# 	plt.savefig("success_vs_expert_queries.png")
	# 	plt.show()

	# def run(self):
    # # Lists to store logs for plotting
	# 	expert_queries = []
	# 	success_rates = []

	# 	self.expert_query_prob = self.cfg.expert_query_prob_init

	# 	train_loss, eval_reward = None, 0
	# 	iterable = trange(self.cfg.total_training_episodes)
	# 	for ep_num in iterable:
	# 		iterable.set_description('Collecting exp')
	# 		self.model.eval()

	# 		obs_np = self.train_env.reset(reset_goal=True)
	# 		goal_np = self.train_env.goal

	# 		# Initialize last_action to zero (or random). The choice is not critical
	# 		# but we need something for the first step.
	# 		last_action_np = np.zeros_like(self.train_env.action_space.sample())

	# 		ep_train_reward = 0.
	# 		ep_length = 0.
	# 		done = False
	# 		obs = obs_np

	# 		while not done:
	# 			obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)
	# 			norm_goal = torch.from_numpy(
	# 				goal_np / np.array([self.train_env.height, self.train_env.width])
	# 			).float().unsqueeze(0).to(self.device)

	# 			with torch.no_grad():
	# 				action_tensor = self.model(obs_tensor, norm_goal)
	# 			current_action_np = action_tensor.squeeze().cpu().numpy()

	# 			# Step environment
	# 			obs_np, reward, done, info = self.train_env.step(current_action_np)
	# 			ep_train_reward += reward
	# 			ep_length += 1.

	# 			# Decide if we want to query the expert
	# 			if self.should_query_expert(obs_np, goal_np, last_action_np, current_action_np):
	# 				expert_action = self.train_env.get_expert_action()
	# 				self.expert_buffer.insert(obs_np, goal_np, expert_action)

	# 			last_action_np = current_action_np
	# 			obs = obs_np

	# 		# Re-initialize and train if needed
	# 		if (ep_num + 1) % self.cfg.train_every == 0:
	# 			iterable.set_description('Training model')
	# 			self.model, self.optimizer = initialize_model_and_optim(self.cfg)
	# 			train_loss = self.model_training_step()

	# 		# Evaluate if needed
	# 		if ep_num % self.cfg.eval_every == 0:
	# 			iterable.set_description('Evaluating model')
	# 			eval_reward, episode_length, success_rate = self.eval(ep_num)
				
	# 			# Log
	# 			expert_queries.append(self.train_env.expert_calls)
	# 			success_rates.append(success_rate)
	# 			print(f"Episode {ep_num}, Expert queries: {self.train_env.expert_calls}, Success Rate: {success_rate}")

	# 		# Decay the random portion each episode
	# 		self.expert_query_prob *= self.cfg.expert_query_prob_decay

	# 		iterable.set_postfix({
	# 			'Train loss': train_loss,
	# 			'Train reward': ep_train_reward,
	# 			'Eval reward': eval_reward
	# 		})

	# 	# Plot
	# 	plt.figure(figsize=(8, 6))
	# 	plt.plot(expert_queries, success_rates, marker='o', linestyle='-', linewidth=2)
	# 	plt.xlabel("Number of Expert Queries")
	# 	plt.ylabel("Success Rate")
	# 	plt.title("Success Rate vs. Number of Expert Queries (Confidence-based)")
	# 	plt.grid(True)
	# 	plt.savefig("success_vs_expert_queries_confidence.png")
	# 	plt.show()

	# def get_expert_query_probability(cfg, ep_num):
	# 	"""
	# 	Returns the probability of querying the expert at the current episode number (ep_num).
	# 	Phase 1: full queries
	# 	Phase 2: decaying
	# 	Phase 3: small fixed prob
	# 	"""
	# 	# Phase 1
	# 	if ep_num < cfg.phase1_episodes:
	# 		return 1.0

	# 	# Phase 2
	# 	elif ep_num < cfg.phase2_episodes:
	# 		# number of episodes in phase2 so far
	# 		phase2_prog = ep_num - cfg.phase1_episodes
	# 		# decaying schedule
	# 		prob = cfg.phase2_query_prob_init * (cfg.phase2_query_prob_decay ** phase2_prog)
	# 		return prob

	# 	# Phase 3
	# 	else:
	# 		return cfg.phase3_query_prob
	def run(self):
		train_loss = None
		total_episodes = self.cfg.total_training_episodes
		iterable = trange(total_episodes)

		for ep_num in iterable:
			# Probability for this episode
			query_prob = self.get_expert_query_probability(ep_num)

			# Reset environment
			obs_np = self.train_env.reset(reset_goal=True)
			goal_np = self.train_env.goal

			ep_train_reward = 0.
			done = False
			obs = obs_np

			while not done:
				# Convert obs & goal for model
				obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)
				norm_goal = torch.from_numpy(
					goal_np / np.array([self.train_env.height, self.train_env.width])
				).float().unsqueeze(0).to(self.device)

				with torch.no_grad():
					action_tensor = self.model(obs_tensor, norm_goal)
				action = action_tensor.squeeze().cpu().numpy()

				obs_np, reward, done, info = self.train_env.step(action)
				ep_train_reward += reward
				obs = obs_np

				# Possibly query the expert
				if np.random.rand() < query_prob:
					expert_action = self.train_env.get_expert_action()
					self.expert_buffer.insert(obs_np, goal_np, expert_action)

			# Reinitialize and train if needed
			if (ep_num + 1) % self.cfg.train_every == 0:
				self.model, self.optimizer = initialize_model_and_optim(self.cfg)
				train_loss = self.model_training_step()

			# Evaluate if needed
			if ep_num % self.cfg.eval_every == 0:
				eval_reward, episode_length, success_rate = self.eval(ep_num)
				self.expert_queries.append(self.train_env.expert_calls)
				self.success_rates.append(success_rate)
				print(f"[Ep {ep_num}] Expert calls: {self.train_env.expert_calls}, success: {success_rate}")

			iterable.set_postfix({
				'Train loss': train_loss,
				'Train reward': ep_train_reward,
			})

		# Plot after training
		plt.figure(figsize=(8,6))
		plt.plot(self.expert_queries, self.success_rates, marker='o', linestyle='-')
		plt.xlabel("Number of Expert Queries")
		plt.ylabel("Success Rate")
		plt.title("Success Rate vs. Expert Queries (Phased DAgger)")
		plt.grid(True)
		plt.savefig("phased_queries_plot.png")
		plt.show()

			
	def should_query_expert(
		self,
		obs_np: np.ndarray,
		goal_np: np.ndarray,
		last_action_np: np.ndarray,
		current_action_np: np.ndarray,
	) -> bool:
		"""
		Decide whether to query the expert at this step.
		We combine:
		1) Decaying random factor (self.expert_query_prob)
		2) Policy 'uncertainty' if the predicted action changed a lot from last step
		3) Distance from goal if agent is still far away
		"""
		# 1) Random check with decaying probability
		rand_check = (np.random.rand() < self.expert_query_prob)

		# 2) "Uncertainty" if new action differs from last action
		# (This is just a placeholder for a real confidence measure.)
		action_diff = np.linalg.norm(current_action_np - last_action_np)
		uncertain = (action_diff > self.cfg.confidence_threshold)

		# 3) Distance from goal
		# Since env returns normalized obs in [0,1], we do the same for goal
		# or we compare raw coordinates. Here we assume obs is normalized,
		# but your environment may differ. Check your env's reset/step logic.
		agent_pos = obs_np  # in [0,1]
		goal_pos = goal_np / np.array([self.train_env.height, self.train_env.width])
		dist = np.linalg.norm(agent_pos - goal_pos)
		far_from_goal = (dist > self.cfg.distance_threshold)

		# We can require any or all conditions. For example:
		# "If either random check passes OR we are uncertain or far from goal, query."
		# Or we can do a stricter approach. It's up to you. For demonstration:
		if rand_check or uncertain or far_from_goal:
			return True
		return False


@hydra.main(config_path='.', config_name='train')
def main(cfg):
	# In hydra, whatever is in the train.yaml file is passed on here
	# as the cfg object. To access any of the parameters in the file,
	# access them like cfg.param, for example the learning rate would
	# be cfg.lr
	workspace = Workspace(cfg)
	workspace.run()


if __name__ == '__main__':
	main()