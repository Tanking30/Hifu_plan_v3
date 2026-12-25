import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np
import matplotlib.pyplot as plt
import os

# 配置 matplotlib
plt.switch_backend('Agg')

# 超参数
LEARNING_RATE = 3e-4
GAMMA = 0.99
EPS_CLIP = 0.2
K_EPOCHS = 4
UPDATE_TIMESTEP = 2000
MAX_EPOCHS = 300
HIDDEN_SIZE = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(ActorCritic, self).__init__()
        
        # Actor network
        self.actor = nn.Sequential(
            nn.Linear(state_dim, HIDDEN_SIZE),
            nn.Tanh(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.Tanh(),
            nn.Linear(HIDDEN_SIZE, action_dim),
            nn.Softmax(dim=-1)
        )
        
        # Critic network
        self.critic = nn.Sequential(
            nn.Linear(state_dim, HIDDEN_SIZE),
            nn.Tanh(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.Tanh(),
            nn.Linear(HIDDEN_SIZE, 1)
        )
        
    def forward(self):
        raise NotImplementedError
    
    def act(self, state):
        action_probs = self.actor(state)
        dist = Categorical(action_probs)
        action = dist.sample()
        action_logprob = dist.log_prob(action)
        state_val = self.critic(state)
        
        return action.detach(), action_logprob.detach(), state_val.detach()
    
    def evaluate(self, state, action):
        action_probs = self.actor(state)
        dist = Categorical(action_probs)
        
        action_logprobs = dist.log_prob(action)
        dist_entropy = dist.entropy()
        state_values = self.critic(state)
        
        return action_logprobs, state_values, dist_entropy

class PPO:
    def __init__(self, state_dim, action_dim):
        self.policy = ActorCritic(state_dim, action_dim).to(DEVICE)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=LEARNING_RATE)
        self.policy_old = ActorCritic(state_dim, action_dim).to(DEVICE)
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.MseLoss = nn.MSELoss()
        
    def select_action(self, state):
        with torch.no_grad():
            state = torch.FloatTensor(state).to(DEVICE)
            action, action_logprob, state_val = self.policy_old.act(state)
        
        return action.item(), action_logprob.item(), state_val.item()
    
    def update(self, memory):
        # Convert list to tensor
        old_states = torch.squeeze(torch.stack(memory.states, dim=0)).detach().to(DEVICE)
        old_actions = torch.squeeze(torch.stack(memory.actions, dim=0)).detach().to(DEVICE)
        old_logprobs = torch.squeeze(torch.stack(memory.logprobs, dim=0)).detach().to(DEVICE)
        old_state_values = torch.squeeze(torch.stack(memory.state_values, dim=0)).detach().to(DEVICE)
        
        # Monte Carlo estimate of rewards:
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(memory.rewards), reversed(memory.is_terminals)):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + (GAMMA * discounted_reward)
            rewards.insert(0, discounted_reward)
            
        # Normalizing the rewards
        rewards = torch.tensor(rewards, dtype=torch.float32).to(DEVICE)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)
        
        # Advantage
        advantages = rewards.detach() - old_state_values.detach()

        policy_loss_list = []
        value_loss_list = []
        
        # Optimize policy for K epochs
        for _ in range(K_EPOCHS):
            # Evaluating old actions and values
            logprobs, state_values, dist_entropy = self.policy.evaluate(old_states, old_actions)
            
            # match state_values tensor dimensions with rewards tensor
            state_values = torch.squeeze(state_values)
            
            # Finding the ratio (pi_theta / pi_theta__old)
            ratios = torch.exp(logprobs - old_logprobs.detach())

            # Finding Surrogate Loss
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1-EPS_CLIP, 1+EPS_CLIP) * advantages

            # Separate losses for logging
            loss_policy = -torch.min(surr1, surr2).mean()
            loss_value = 0.5 * self.MseLoss(state_values, rewards)
            loss_entropy = 0.01 * dist_entropy.mean() # Bonus for entropy (maximize it -> minimize negative)

            # final loss
            loss = loss_policy + loss_value - loss_entropy
            
            # take gradient step
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            policy_loss_list.append(loss_policy.item())
            value_loss_list.append(loss_value.item())
            
        # Copy new weights into old policy
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        return np.mean(policy_loss_list), np.mean(value_loss_list)

class Memory:
    def __init__(self):
        self.actions = []
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.state_values = []
        self.is_terminals = []
    
    def clear_memory(self):
        del self.actions[:]
        del self.states[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.state_values[:]
        del self.is_terminals[:]

def train():
    env_name = "CartPole-v1"
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    ppo = PPO(state_dim, action_dim)
    memory = Memory()
    
    print(f"Training on {env_name} with Device {DEVICE}")
    print("------------------------------------------------------------")
    
    time_step = 0
    i_episode = 0
    
    # Trackers for plotting
    rewards_history = []
    policy_loss_history = []
    value_loss_history = []
    
    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_reward = 0
        episodes_in_epoch = 0
        
        # 简单起见，这里每一轮训练一定步数或者一定episode
        # 为了符合 "train X epochs" 的逻辑，我们这里定义 1 epoch = 跑满 UPDATE_TIMESTEP 步并更新一次
        
        steps_in_epoch = 0
        
        while steps_in_epoch < UPDATE_TIMESTEP:
            state, _ = env.reset()
            episodic_reward = 0
            
            for t in range(1000): # max steps per episode
                time_step += 1
                steps_in_epoch += 1
                
                # Running policy_old:
                action, logprob, state_val = ppo.select_action(state)
                
                state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                
                # Saving reward and is_terminals:
                memory.states.append(torch.FloatTensor(state))
                memory.actions.append(torch.tensor(action))
                memory.logprobs.append(torch.FloatTensor([logprob]))
                memory.state_values.append(torch.FloatTensor([state_val]))
                memory.rewards.append(reward)
                memory.is_terminals.append(done)
                
                episodic_reward += reward
                
                if done:
                    break
            
            epoch_reward += episodic_reward
            episodes_in_epoch += 1
            i_episode += 1

        # Update PPO agent
        avg_policy_loss, avg_value_loss = ppo.update(memory)
        memory.clear_memory()
        
        avg_reward = epoch_reward / episodes_in_epoch
        rewards_history.append(avg_reward)
        policy_loss_history.append(avg_policy_loss)
        value_loss_history.append(avg_value_loss)
        
        print(f"Epoch: {epoch}/{MAX_EPOCHS} \t Avg Reward: {avg_reward:.2f} \t P-Loss: {avg_policy_loss:.4f} \t V-Loss: {avg_value_loss:.4f}")
        
        if avg_reward > env.spec.reward_threshold: 
             print("########## Solved! ##########")
             # break # optional

    return rewards_history, policy_loss_history, value_loss_history

def plot_curves(rewards, policy_losses, value_losses):
    fig, axs = plt.subplots(3, 1, figsize=(10, 15))
    
    # Reward
    axs[0].plot(rewards, label='Average Reward', color='blue')
    axs[0].set_title('Training Reward')
    axs[0].set_ylabel('Reward')
    axs[0].set_xlabel('Epoch')
    axs[0].grid(True)
    axs[0].legend()
    
    # Policy Loss
    axs[1].plot(policy_losses, label='Policy Loss', color='green')
    axs[1].set_title('Policy Loss')
    axs[1].set_ylabel('Loss')
    axs[1].set_xlabel('Epoch')
    axs[1].grid(True)
    axs[1].legend()

    # Value Loss
    axs[2].plot(value_losses, label='Value Loss', color='red')
    axs[2].set_title('Value Loss')
    axs[2].set_ylabel('Loss')
    axs[2].set_xlabel('Epoch')
    axs[2].grid(True)
    axs[2].legend()
    
    plt.tight_layout()
    plt.savefig('cartpole_training_curves.png')
    print("Curves saved to cartpole_training_curves.png")

if __name__ == '__main__':
    rewards, policy_losses, value_losses = train()
    plot_curves(rewards, policy_losses, value_losses)
