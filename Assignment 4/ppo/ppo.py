"""
    The file contains the PPO class to train with.
    NOTE: Original PPO pseudocode can be found here: https://spinningup.openai.com/en/latest/_images/math/e62a8971472597f4b014c2da064f636ffe365ba3.svg
"""

import gymnasium as gym
import time
import torch.nn.functional as F
import numpy as np

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.distributions import MultivariateNormal
import pandas as pd
from .base_alg import BasePolicyGradient


class PPO(BasePolicyGradient):
    """
        This is the PPO class we will use as our model in main.py
    """

    def __init__(self, policy_class, env, **hyperparameters):
        """
            Initializes the PPO model, including hyperparameters.

            Parameters:
                policy_class - the policy class to use for our actor/critic networks.
                env - the environment to train on.
                hyperparameters - all extra arguments passed into PPO that should be hyperparameters.

            Returns:
                None
        """
        super().__init__(policy_class, env, **hyperparameters)
        # TODO: Initialize critic network
        obs_dim = env.observation_space.shape[0]
        hidden_size = 128
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 2*hidden_size),
            nn.Tanh(),
            nn.Linear(2*hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )
        critic_lr = hyperparameters.get('lr')
        self.critic_optim = Adam(self.critic.parameters(), lr=critic_lr)

    def learn(self, total_timesteps):
        """
            Train the actor and critic networks. Here is where the main PPO algorithm resides.

            Parameters:
                total_timesteps - the total number of timesteps to train for

            Return:
                None
        """
        print(
            f"Learning... Running {self.max_timesteps_per_episode} timesteps per episode, ", end='')
        print(
            f"{self.timesteps_per_batch} timesteps per batch for a total of {total_timesteps} timesteps")
        t_so_far = 0  # Timesteps simulated so far
        i_so_far = 0  # Iterations ran so far
        progress_records = []
        while t_so_far < total_timesteps:
            batch_obs, batch_acts, batch_log_probs, batch_rtgs, batch_lens = self.rollout()
            t_so_far += np.sum(batch_lens)
            i_so_far += 1
            self.logger['t_so_far'] = t_so_far
            self.logger['i_so_far'] = i_so_far

            avg_ep_return = np.mean([np.sum(ep_rews) for ep_rews in self.logger['batch_rews']])
            progress_records.append({
                "iteration": i_so_far,
                "t_so_far": t_so_far,
                "avg_ep_return": avg_ep_return
            })
            with torch.no_grad():
                V_prev,_ = self.evaluate(batch_obs,batch_acts,batch_rtgs)
            A_k = batch_rtgs - V_prev
            A_k = (A_k - A_k.mean()) / (A_k.std() + 1e-10)

            for _ in range(self.n_updates_per_iteration):

                mean = self.actor(batch_obs)
                dist = MultivariateNormal(mean, self.cov_mat)
                log_probs = dist.log_prob(batch_acts)
                ratio = torch.exp(log_probs - batch_log_probs)
                surr_obj1 = ratio * A_k
                surr_obj2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * A_k

                actor_loss = -torch.min(surr_obj1, surr_obj2).mean()

                V = self.critic(batch_obs).squeeze()
                critic_loss = F.mse_loss(V, batch_rtgs)

                self.actor_optim.zero_grad()
                actor_loss.backward(retain_graph=True)
                self.actor_optim.step()

                self.critic_optim.zero_grad()
                critic_loss.backward()
                self.critic_optim.step()

                self.logger['actor_losses'].append(actor_loss.detach())

            self._log_summary()

            # Save our model if it's time
            if i_so_far % self.save_freq == 0:
                torch.save(self.actor.state_dict(), './ppo_actor.pth')
                torch.save(self.critic.state_dict(), './ppo_critic.pth')

        progress_df = pd.DataFrame(progress_records)
        progress_df.to_csv('training_progress_reinforce_42_pb.csv', index=False)
        print("Training progress saved to training_progress.csv")

    def evaluate(self, batch_obs, batch_acts, batch_rtgs):
        """
            Estimate the values of each observation, and the log probs of
            each action in the most recent batch with the most recent
            iteration of the actor network. Should be called from learn.

            Parameters:
                batch_obs - the observations from the most recently collected batch as a tensor.
                            Shape: (number of timesteps in batch, dimension of observation)
                batch_acts - the actions from the most recently collected batch as a tensor.
                            Shape: (number of timesteps in batch, dimension of action)
                batch_rtgs - the rewards-to-go calculated in the most recently collected
                                batch as a tensor. Shape: (number of timesteps in batch)
        """
        # TODO: Query critic network for a value V for each batch_obs. Shape of V should be same as batch_rtgs
        if not isinstance(batch_obs, torch.Tensor):
            batch_obs = torch.tensor(batch_obs, dtype=torch.float32)
        if not isinstance(batch_acts, torch.Tensor):
            batch_acts = torch.tensor(batch_acts, dtype=torch.float32)

        # TODO: Query critic network for a value V for each batch_obs.
        # Shape of V should be the same as batch_rtgs. Squeeze to remove redundant dimensions.
        V = self.critic(batch_obs).squeeze()

        # Calculate the log probabilities of batch actions using most recent actor network.
        # This segment of code is similar to that in get_action()
        mean = self.actor(batch_obs)
        dist = MultivariateNormal(mean, self.cov_mat)
        log_probs = dist.log_prob(batch_acts)

        # Return the value vector V of each observation in the batch
        # and log probabilities log_probs of each action in the batch
        return V, log_probs
