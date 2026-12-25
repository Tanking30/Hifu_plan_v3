import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import os
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from train import Trainer
from config import Config

# 设置 matplotlib 后端为 Agg，避免在无显示器环境下报错
plt.switch_backend('Agg')

class RLTrainer(Trainer):
    """
    专门用于强化学习 (PPO) 微调的 Trainer。
    继承自 Trainer 以复用数据加载和网络结构，但重写训练循环。
    """
    def __init__(self, config, dataset_path, checkpoint_path):
        super().__init__(config, dataset_path)
        
        # 兼容性：Trainer 中使用的是 expert_sim
        self.simulator = self.expert_sim
        
        # 加载预训练模型
        self.load_checkpoint(checkpoint_path)
        
        # 调整优化器学习率（微调通常需要较小的 LR）
        # 如果需要，可以重新初始化优化器
        self.optimizer = torch.optim.Adam(
            self.network.parameters(),
            lr=1e-5,  # 提高学习率以加快对新策略(如跳过步骤)的适应
            weight_decay=config.weight_decay
        )
        
        # PPO 超参数
        self.ppo_epochs = 8        # 增加更新次数，让每个 Batch 被充分利用
        self.clip_param = 0.2      # PPO Clip 范围
        self.entropy_coef = 0.05   # 再次增加熵正则化 (0.02 -> 0.05) 以应对 Policy Loss 不降和探索不足的问题
        self.value_loss_coef = 0.5 # Value Loss 系数
        self.max_grad_norm = 0.5   # 梯度裁剪

    def load_checkpoint(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint not found at {path}")
            
        print(f"Loading checkpoint from {path}...")
        checkpoint = torch.load(path, map_location=self.config.device)
        
        # 加载模型权重
        if 'model_state_dict' in checkpoint:
            # 使用 strict=False 允许加载旧模型（自动忽略新增的 value_head/log_std）
            missing, unexpected = self.network.load_state_dict(checkpoint['model_state_dict'], strict=False)
            if missing:
                print(f"⚠️ Missing keys (initialized randomly): {missing}")
        else:
            self.network.load_state_dict(checkpoint, strict=False) # 兼容只保存 state_dict 的情况
            
        print("✅ Pretrained model loaded successfully.")

    def plot_training_results(self, history, save_dir='results'):
        os.makedirs(save_dir, exist_ok=True)
        epochs = range(1, len(history['rewards']) + 1)
        
        # 创建一个包含多个子图的 Figure - 改为 3x2 布局以容纳更多指标
        fig, axs = plt.subplots(3, 2, figsize=(12, 15))
        fig.suptitle('RL Training Metrics', fontsize=16)
        
        # 1. Reward
        axs[0, 0].plot(epochs, history['rewards'], 'b-')
        axs[0, 0].set_title('Average Reward per Epoch')
        axs[0, 0].set_xlabel('Epoch')
        axs[0, 0].set_ylabel('Reward')
        axs[0, 0].grid(True)

        # 2. Coverage (Completion Rate) - 新增
        axs[0, 1].plot(epochs, history['coverages'], 'r-')
        axs[0, 1].set_title('Average Coverage Rate')
        axs[0, 1].set_xlabel('Epoch')
        axs[0, 1].set_ylabel('Coverage (0-1)')
        axs[0, 1].grid(True)

        # 3. Policy Loss
        axs[1, 0].plot(epochs, history['policy_losses'], 'm-')
        axs[1, 0].set_title('Average Policy Loss')
        axs[1, 0].set_xlabel('Epoch')
        axs[1, 0].set_ylabel('Loss')
        axs[1, 0].grid(True)

        # 4. Value Loss
        axs[1, 1].plot(epochs, history['value_losses'], 'c-')
        axs[1, 1].set_title('Average Value Loss')
        axs[1, 1].set_xlabel('Epoch')
        axs[1, 1].set_ylabel('Loss')
        axs[1, 1].grid(True)
        
        # 5. Episode Length
        axs[2, 0].plot(epochs, history['lens'], 'g-')
        axs[2, 0].set_title('Average Episode Length')
        axs[2, 0].set_xlabel('Epoch')
        axs[2, 0].set_ylabel('Steps')
        axs[2, 0].grid(True)

        # 6. 删除多余的子图或者留白
        axs[2, 1].axis('off')
        
        plt.tight_layout()
        save_path = os.path.join(save_dir, 'rl_training_curves.png')
        plt.savefig(save_path)
        plt.close()
        # print(f"📈 Training curves saved to {save_path}")

    def run_ppo_training(self, num_epochs=300):
        print(f"🚀 Starting RL Finetuning for {num_epochs} epochs...")
        self.network.train()
        
        best_reward = -float('inf')
        
        # 记录训练历史
        history = {
            'rewards': [],
            'lens': [],
            'coverages': [],
            'policy_losses': [],
            'value_losses': []
        }
        
        for epoch in range(num_epochs):
            epoch_rewards = []
            epoch_lens = []
            epoch_coverages = []
            epoch_policy_losses = []
            epoch_value_losses = []
            
            pbar = tqdm(self.train_loader, desc=f"RL Epoch {epoch+1}/{num_epochs}")
            
            for batch in pbar:
                # 1. 收集数据 (Rollout)
                # 这一步最耗时，因为要跑 Simulator
                rollout_data = self.collect_rollout(batch)
                
                # 2. PPO 更新 (在收集到的数据上更新多次)
                loss_info = self.update_ppo(rollout_data)
                
                # 记录统计信息
                avg_rew = rollout_data['rewards'].mean().item()
                epoch_rewards.append(avg_rew)
                epoch_lens.append(rollout_data['episode_lens'])
                epoch_coverages.append(rollout_data['coverages'])
                epoch_policy_losses.append(loss_info['policy_loss'])
                epoch_value_losses.append(loss_info['value_loss'])
                
                pbar.set_postfix({
                    "Rew": f"{avg_rew:.2f}",
                    "Len": f"{np.mean(rollout_data['episode_lens']):.1f}", 
                    "Cov": f"{np.mean(rollout_data['coverages']):.2f}"
                })

            # Epoch Summary
            mean_reward = np.mean(epoch_rewards)
            mean_len = np.mean([item for sublist in epoch_lens for item in sublist])
            mean_cov = np.mean([item for sublist in epoch_coverages for item in sublist])
            mean_policy_loss = np.mean(epoch_policy_losses)
            mean_value_loss = np.mean(epoch_value_losses)
            
            # 更新历史
            history['rewards'].append(mean_reward)
            history['lens'].append(mean_len)
            history['coverages'].append(mean_cov)
            history['policy_losses'].append(mean_policy_loss)
            history['value_losses'].append(mean_value_loss)
            
            print(f"\n📊 Epoch {epoch+1} Summary:")
            print(f"  Avg Reward: {mean_reward:.4f}")
            print(f"  Avg Length: {mean_len:.1f} steps")
            print(f"  Avg Coverage: {mean_cov:.4f}")
            print(f"  Avg Policy Loss: {mean_policy_loss:.4f}")
            print(f"  Avg Value Loss: {mean_value_loss:.4f}")
            
            # 绘制曲线
            self.plot_training_results(history)
            
            # 保存最佳模型
            if mean_reward > best_reward:
                best_reward = mean_reward
                self._save_checkpoint(epoch + 1, suffix="best_rl")
            
            # 定期保存
            if (epoch + 1) % 5 == 0:
                self._save_checkpoint(epoch + 1, suffix="rl")

    def collect_rollout(self, batch):
        """
        采样当前策略，并在 Simulator 中执行以获得 Reward
        """
        self.network.eval() # 采样时不更动 BN 等，保持稳定
        
        target_masks = batch['target_mask']
        thermal_fields = batch['thermal_field']
        batch_size = len(target_masks)

        with torch.no_grad():
            # 获取策略分布
            logits, values = self.network(target_masks=target_masks, thermal_fields=thermal_fields)
            
            # 使用 log_std 构建分布
            if hasattr(self.network, 'log_std'):
                log_std = self.network.log_std
            else:
                log_std = torch.zeros_like(logits[0]) - 0.5
                
            std = torch.exp(log_std)
            dist = Normal(logits, std)
            
            # 采样动作 [B, Output_Size]
            raw_actions = dist.sample()
            log_probs = dist.log_prob(raw_actions).sum(dim=-1) # [B]
            
        # 将采样出的 Raw Actions 转换为物理轨迹并跑分
        rewards = []
        episode_lens = []
        coverages = []
        
        # 逐个样本跑仿真 (可以考虑并行化，但 python 多进程传 tensor 比较麻烦，暂时串行)
        for i in range(batch_size):
            trajectory = self._decode_action_to_trajectory(raw_actions[i])
            
            # 运行仿真器获得 Reward
            # run_plan_for_reward 是我们在 simulator.py 中新加的方法
            r, info = self.simulator.run_plan_for_reward(
                trajectory, 
                target_masks[i], 
                depth=40, # 深度可以从 batch 里读，这里暂时 mock
                max_shots=self.config.max_shots
            )
            
            rewards.append(r)
            episode_lens.append(info.get('shots', 0))
            coverages.append(info.get('completion', 0.0))

        # 奖励放缩 Normalization (关键修正)
        # 将 [0, 200] 缩放到 [-1, 1] 左右，以便 Value Network 能够学习
        # 否则 MSE Loss 会爆炸 (40000+)，导致梯度不稳定
        rewards = torch.tensor(rewards, device=self.config.device, dtype=torch.float32)
        rewards = rewards * 0.01 
        
        values = values.squeeze(-1) # [B]
        
        return {
            "target_masks": target_masks,
            "thermal_fields": thermal_fields,
            "raw_actions": raw_actions, # [B, A]
            "old_log_probs": log_probs, # [B]
            "values": values,           # [B]
            "rewards": rewards,         # [B]
            "episode_lens": episode_lens,
            "coverages": coverages
        }

    def update_ppo(self, rollout_data):
        """
        使用收集到的数据进行多次 PPO 更新
        """
        self.network.train()
        
        target_masks = rollout_data['target_masks']
        thermal_fields = rollout_data['thermal_fields']
        raw_actions = rollout_data['raw_actions']
        old_log_probs = rollout_data['old_log_probs']
        values = rollout_data['values']
        rewards = rollout_data['rewards']
        
        # 计算 Advantage
        # 因为我们是 Bandit Setting (一步到头)，Steps=1
        # Advantage = Reward - Value
        advantages = rewards - values.detach()
        
        # 标准化 Advantage
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        for _ in range(self.ppo_epochs):
            self.optimizer.zero_grad()
            
            # 重新前向传播
            curr_logits, curr_values = self.network(target_masks=target_masks, thermal_fields=thermal_fields)
            
            # 使用当前的 log_std
            log_std = self.network.log_std
            std = torch.exp(log_std)
            dist = Normal(curr_logits, std)
            
            # 计算新的 Log Probs
            curr_log_probs = dist.log_prob(raw_actions).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1).mean()
            
            # Ratio
            ratio = torch.exp(curr_log_probs - old_log_probs)
            
            # Surrogate Loss
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()
            
            # Value Loss
            # 使用 SmoothL1Loss (Huber Loss) 替代 MSE，对异常值更鲁棒
            value_loss = F.smooth_l1_loss(curr_values.squeeze(-1), rewards)
            
            # Total Loss
            loss = policy_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy
            
            # 检查是否有 NaN
            if torch.isnan(loss):
                print(f"⚠️ Loss is NaN! Policy: {policy_loss.item()}, Value: {value_loss.item()}, Entropy: {entropy.item()}")
                continue
                
            loss.backward()
            tuple
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
            self.optimizer.step()
            
        return {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item()
        }

    def _decode_action_to_trajectory(self, raw_action):
        """
        将网络输出的 Raw Tensor [1500] 解码为 Simulator 可用的轨迹 List
        复用 self.pos_scale
        """
        per_action = self.per_action_dim # 5
        num_actions = raw_action.numel() // per_action
        
        min_on = float(self.config.min_duration_on)
        max_on = float(self.config.max_duration_on)
        min_off = float(self.config.min_duration_off)
        max_off = float(self.config.max_duration_off)
        
        trajectory = []
        for a in range(num_actions):
            seg = raw_action[a*per_action : (a+1)*per_action]
            
            # pos: tanh * scale
            pos_x = torch.tanh(seg[0]) * self.pos_scale
            pos_y = torch.tanh(seg[1]) * self.pos_scale
            
            # probability to include the shot (learnable stop)
            prob = torch.sigmoid(seg[2])
            if prob < 0.5:
                continue

            # time: sigmoid
            ton = torch.sigmoid(seg[3]) * (max_on - min_on) + min_on
            toff = torch.sigmoid(seg[4]) * (max_off - min_off) + min_off
            
            trajectory.append({
                'position': [pos_x.item(), pos_y.item(), 0.0],
                'duration_on': ton.item(),
                'duration_off': toff.item()
            })
            
        return trajectory

    def _save_checkpoint(self, epoch, suffix="rl"):
        checkpoint_path = os.path.join(
            self.config.model_save_path, 
            f"model_epoch_{epoch}_{suffix}.pth"
        )
        os.makedirs(self.config.model_save_path, exist_ok=True)
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, checkpoint_path)
        print(f"💾 Checkpoint saved: {checkpoint_path}")


if __name__ == "__main__":
    # 配置
    config = Config()
    config.batch_size = 32 # RL 需要较大的 Batch 来稳定梯度估计 (4 -> 32)
    
    # 路径设置
    dataset_path = "dataset/training_data.pkl"
    # 这里填写你要加载的 Checkpoint 路径
    checkpoint_path = "models/model_epoch_300.pth" 
    
    if not os.path.exists(checkpoint_path):
        # 尝试找一个存在的
        saved_models = sorted([f for f in os.listdir("models") if f.endswith(".pth")])
        if saved_models:
            checkpoint_path = os.path.join("models", saved_models[-1])
            print(f"⚠️ 指定的 checkpoint 不存在，自动选择最新的: {checkpoint_path}")
    
    # 初始化强化学习训练器
    trainer = RLTrainer(config, dataset_path, checkpoint_path)
    
    # 开始纯强化学习微调
    trainer.run_ppo_training(num_epochs=300)
