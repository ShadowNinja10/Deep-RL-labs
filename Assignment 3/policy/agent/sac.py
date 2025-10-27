import torch
import torch.nn.functional as F

import utils
from agent.networks.actor import Actor_SAC
from agent.networks.critic import Critic
import torch.optim as optim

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

        self.actor = Actor_SAC(repr_dim=obs_shape[-1], action_shape=action_shape, hidden_dim=hidden_dim).to(self.device)
        self.actor_target = Actor_SAC(repr_dim=obs_shape[-1], action_shape=action_shape, hidden_dim=hidden_dim).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())

        self.critic = Critic(repr_dim=obs_shape[-1], action_shape=action_shape, hidden_dim=hidden_dim).to(self.device)
        self.critic_target = Critic(repr_dim=obs_shape[-1], action_shape=action_shape, hidden_dim=hidden_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        # Learnable temperature parameter
        self.alpha = torch.tensor(0.0, requires_grad=True, device=self.device)
        
        # Target entropy 
        self.target_entropy = -float(action_shape[0]) * 4

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=10*self.lr)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=5*self.lr)
        self.alpha_opt = optim.Adam([self.alpha], lr=10*self.lr)

        self.train()
        self.critic_target.train()
        self.actor_target.train()

    def __repr__(self):
        return "sac"

    def train(self, training=True):
        self.training = training
        self.actor.train(training)
        self.critic.train(training)

    def act(self, obs, step, eval_mode):
        obs = torch.as_tensor(obs, device=self.device).float().unsqueeze(0)
        dist = self.actor(obs)
        if eval_mode:
            action = dist.mean
        else:
            if step < self.num_expl_steps:
                action = 2 * torch.rand_like(dist.mean) - 1
            else:
                action = dist.rsample()
        return action.cpu().numpy()[0]

    def update_critic(self, obs, action, reward, discount, next_obs, step):
        metrics = dict()

        with torch.no_grad():
            next_dist = self.actor_target(next_obs)
            next_action = next_dist.rsample()
            alpha = self.alpha  
            ent = alpha * next_dist.log_prob(next_action).sum(-1, keepdim=True)
            target_Q = reward + discount * (self.critic_target(next_obs, next_action) - ent)
        
        Q_val = self.critic(obs, action)
        critic_loss = F.mse_loss(Q_val, target_Q)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        if self.use_tb:
            metrics["critic_target_q"] = target_Q.mean().item()
            metrics["critic_loss"] = critic_loss.item()
        return metrics

    def update_actor(self, obs, step):
        metrics = dict()
        dist = self.actor(obs)
        action = dist.rsample()
        log_prob = dist.log_prob(action).sum(-1, keepdim=True)
        Q_val = self.critic(obs, action)
        alpha = self.alpha
        actor_loss = (alpha * log_prob - Q_val).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        alpha_loss = -(self.alpha * (log_prob + self.target_entropy).detach()).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        if self.use_tb:
            metrics["actor_loss"] = actor_loss.item()
            metrics["actor_logprob"] = log_prob.mean().item()
            metrics["actor_ent"] = dist.entropy().sum(dim=-1).mean().item()
            metrics["alpha_loss"] = alpha_loss.item()
            metrics["alpha"] = alpha.item()

        return metrics

    def update(self, replay_iter, step):
        metrics = dict()
        if step % self.update_every_steps != 0:
            return metrics

        batch = next(replay_iter)
        obs, action, reward, discount, next_obs = utils.to_torch(batch, self.device)
        obs = obs.float()
        next_obs = next_obs.float()
        action, reward, discount = action.float(), reward.float(), discount.float()

        if self.use_tb:
            metrics["batch_reward"] = reward.mean().item()

        metrics.update(self.update_critic(obs, action, reward, discount, next_obs, step))
        metrics.update(self.update_actor(obs.detach(), step))

        utils.soft_update_params(self.critic, self.critic_target, self.critic_target_tau)
        utils.soft_update_params(self.actor, self.actor_target, self.actor_target_tau)

        return metrics

    def save_snapshot(self):
        keys_to_save = ["actor", "critic"]
        payload = {k: self.__dict__[k].state_dict() for k in keys_to_save}
        return payload