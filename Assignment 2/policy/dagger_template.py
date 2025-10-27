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

		self.apply(weight_init)

	def forward(self, obs, goal):
		# TODO pass it forward through your network.
		obs = torch.cat([obs, goal], dim=-1)
		obs = F.relu(self.fc1(obs))
		obs = F.relu(self.fc2(obs))
		# Using tanh so that output actions are in (-1, 1)
		obs = torch.tanh(self.fc3(obs))
		return obs



def initialize_model_and_optim(cfg):
    goal_dim = cfg.obs_dim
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
			obs_batch = torch.from_numpy(obs_batch).float().to(self.device)
			goal_batch = torch.from_numpy(goal_batch).float().to(self.device)
			action_batch = torch.from_numpy(action_batch).float().to(self.device)
			
			pred_action = self.model(obs_batch, goal_batch)
			loss = self.loss_function(pred_action, action_batch)
			
			self.optimizer.zero_grad()
			loss.backward()
			self.optimizer.step()

			avg_loss += loss.item()
		avg_loss /= self.cfg.num_training_steps
		return avg_loss


	def is_novel(self, state_np, threshold):
		current_length = len(self.expert_buffer)
		if current_length == 0:
			return True
		buffer_states = self.expert_buffer._obs_buffer[:current_length]
		dists = np.linalg.norm(buffer_states - state_np, axis=1)
		return dists.min() > threshold
	
	def run(self):
		expert_queries = []
		success_rates = []

		train_loss, eval_reward = None, 0
		iterable = trange(self.cfg.total_training_episodes)
		for ep_num in iterable:
			iterable.set_description('Collecting exp')
			self.model.eval()
			ep_train_reward = 0.
			ep_length = 0.


			obs_np = self.train_env.reset(reset_goal=True)
			goal_np = self.train_env.goal
			expert_action = self.train_env.get_expert_action() 
			self.expert_buffer.insert(obs_np, goal_np, expert_action)

			done = False
			obs = obs_np
			while not done:
				obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)
				norm_goal = torch.from_numpy(goal_np).float().unsqueeze(0).to(self.device)
				with torch.no_grad():
					action_tensor = self.model(obs_tensor, norm_goal)
				action = action_tensor.squeeze().detach().cpu().numpy()
				
				obs_np, reward, done, info = self.train_env.step(action)
				ep_train_reward += reward
				ep_length += 1.
				
				'''
				expert_action call at each step
				'''
				expert_action = self.train_env.get_expert_action()
				self.expert_buffer.insert(obs_np, goal_np, expert_action)

				'''Method 1'''
				# if np.random.rand() < 0.3:
				# 	expert_action = self.train_env.get_expert_action()
				# 	self.expert_buffer.insert(obs_np, goal_np, expert_action)

				'''Method 2, 0.0070 is a threshold'''
				# if self.is_novel(obs_np, 0.0070):
				# 	expert_action = self.train_env.get_expert_action()
				# 	self.expert_buffer.insert(obs_np, goal_np, expert_action)

				obs = obs_np

			# Every train_every episodes, retrain the model.
			if (ep_num + 1) % self.cfg.train_every == 0:
				iterable.set_description('Training model')
				# self.model, self.optimizer = initialize_model_and_optim(self.cfg)
				train_loss = self.model_training_step()

			# Every eval_every episodes, evaluate the model.
			if ep_num % self.cfg.eval_every == 0:
				iterable.set_description('Evaluating model')
				eval_reward, episode_length, success_rate = self.eval(ep_num)
				
				expert_queries.append(self.train_env.expert_calls)
				success_rates.append(success_rate)
				tqdm.write(f"Expert queries: {self.train_env.expert_calls}, Success Rate: {success_rate}")

			iterable.set_postfix({
				'Train loss': train_loss,
				'Train reward': ep_train_reward,
				'Eval reward': eval_reward
			})

		# plot generation
		import matplotlib.pyplot as plt
		plt.figure(figsize=(8, 6))
		plt.plot(expert_queries, success_rates, marker='o', linestyle='-', linewidth=2)
		plt.xlabel("Number of Expert Queries")
		plt.ylabel("Success Rate")
		plt.title("Success Rate vs. Number of Expert Queries")
		plt.grid(True)
		plt.savefig("success_vs_expert_queries.png")
		plt.show()


			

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