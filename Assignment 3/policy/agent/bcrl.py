import torch
import torch.nn.functional as F

import utils
from agent.networks.actor import Actor
from agent.networks.critic import Critic


class Agent:
    def __init__(
        self,
        obs_shape,
        action_shape,
        device,
        lr,
        hidden_dim,
        critic_target_tau,
        num_expl_steps,
        update_every_steps,
        stddev_schedule,
        stddev_clip,
        use_tb,
    ):
        self.device = device
        self.lr = lr
        self.critic_target_tau = critic_target_tau
        self.actor_target_tau = critic_target_tau
        self.update_every_steps = update_every_steps
        self.use_tb = use_tb
        self.num_expl_steps = num_expl_steps
        self.stddev_schedule = stddev_schedule
        self.stddev_clip = stddev_clip
        self.bc_weight = 0.1 # applied to the behavior regularization term
        

        self.actor = Actor(repr_dim=obs_shape[-1], action_shape=action_shape, hidden_dim=hidden_dim).to(self.device)
        self.actor_target = Actor(repr_dim=obs_shape[-1], action_shape=action_shape, hidden_dim=hidden_dim).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())

        self.critic = Critic(repr_dim=obs_shape[-1], action_shape=action_shape, hidden_dim=hidden_dim).to(self.device)
        self.critic_target = Critic(repr_dim=obs_shape[-1], action_shape=action_shape, hidden_dim=hidden_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=self.lr)

        self.train()
        self.critic_target.train()
        self.actor_target.train()

    def __repr__(self):
        return "bcrl"

    def train(self, training=True):
        self.training = training
        self.actor.train(training)
        self.critic.train(training)

    def reinit_optimizers(self):
        """
        Reinitialize optimizers for RL after BC training
        """
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=self.lr)

        self.critic_target.load_state_dict(self.critic.state_dict())
        self.actor_target.load_state_dict(self.actor.state_dict())

    def act(self, obs, step, eval_mode):
        obs = torch.as_tensor(obs, device=self.device).float()

        stddev = utils.schedule(self.stddev_schedule, step)

        dist = self.actor(obs.unsqueeze(0), stddev)

        if eval_mode:
            action = dist.mean
        else:
            if step < self.num_expl_steps:
                action = torch.FloatTensor(obs.shape[0], self.actor.policy[-2].out_features).uniform_(-1, 1).to(self.device)
            else:
                action = dist.sample()

        return action.cpu().numpy()[0]

    def update_bc(self, expert_replay_iter, step):
        metrics = dict()

        batch = next(expert_replay_iter)
        obs, action = utils.to_torch(batch, self.device)
        obs, action = obs.float(), action.float()

        stddev = utils.schedule(self.stddev_schedule, step)

        dist = self.actor(obs, stddev)
        log_prob = dist.log_prob(action).sum(-1, keepdim=True)
		
        actor_loss = -log_prob.mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        if self.use_tb:
            metrics["actor_loss"] = actor_loss.item()
            
        return metrics

    def update_critic(self, obs, action, reward, discount, next_obs, step):
        metrics = dict()

        with torch.no_grad():
            stddev = utils.schedule(self.stddev_schedule, step)
            next_dist = self.actor_target(next_obs, stddev)
            next_action = next_dist.sample()
            target_Q = target_Q = reward + discount * self.critic_target(next_obs, next_action)

        Q = self.critic(obs, action)

        critic_loss = F.mse_loss(Q, target_Q)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        if self.use_tb:
            metrics["critic_target_q"] = target_Q.mean().item()
            metrics["critic_loss"] = critic_loss.item()

        return metrics

    def update_actor(self, obs, obs_bc, action_bc, step):
        metrics = dict()

        stddev = utils.schedule(self.stddev_schedule, step)

        dist = self.actor(obs, stddev)
        action = dist.sample()

        log_prob = dist.log_prob(action).sum(-1, keepdim=True)
        Q = self.critic(obs, action)
        actor_loss = -Q.mean()

        dist_bc = self.actor(obs_bc, stddev)
        bc_loss = -(dist_bc.log_prob(action_bc).sum(-1, keepdim=True).mean())
        actor_loss += bc_loss * self.bc_weight


        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        if self.use_tb:
            metrics["actor_loss"] = actor_loss.item()
            metrics["actor_logprob"] = log_prob.mean().item()
            metrics["actor_ent"] = dist.entropy().sum(dim=-1).mean().item()
            metrics["bc_loss"] = bc_loss.item() * self.bc_weight

        return metrics

    def update_rl(self, replay_iter, expert_replay_iter, step):
        metrics = dict()

        if step % self.update_every_steps != 0:
            return metrics

        batch = next(replay_iter)
        obs, action, reward, discount, next_obs = utils.to_torch(batch, self.device)

        # convert to float
        obs = obs.float()
        next_obs = next_obs.float()
        action, reward, discount = action.float(), reward.float(), discount.float()
        
        # For behavior regularization
        batch = next(expert_replay_iter)
        obs_bc, action_bc = utils.to_torch(batch, self.device)
        obs_bc, action_bc = obs_bc.float(), action_bc.float()

        if self.use_tb:
            metrics["batch_reward"] = reward.mean().item()

        # update critic
        metrics.update(
            self.update_critic(obs, action, reward, discount, next_obs, step)
        )

        # update actor
        metrics.update(
            self.update_actor(
                obs.detach(),
                obs_bc,
                action_bc,
                step,
            )
        )

        # update critic target
        utils.soft_update_params(
            self.critic, self.critic_target, self.critic_target_tau
        )

        utils.soft_update_params(
            self.actor, self.actor_target, self.actor_target_tau
        )

        return metrics

    def save_snapshot(self):
        keys_to_save = ["actor", "critic"]
        payload = {k: self.__dict__[k].state_dict() for k in keys_to_save}
        return payload