import os
import utils
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F 
import matplotlib.pyplot as plt
import numpy as np
import pickle
from tqdm import tqdm
from config import Config
from network import LSTMPolicyNetwork
from visualize import Visualize
from data_generator import load_dataset
from simulator import HIFUSimulator
from torch.utils.data import DataLoader, Dataset, random_split, Subset

class HIFUDataset(Dataset):
    """HIFU数据集类 - 适配字典数据结构"""
    def __init__(self, data_list, config: Config):
        self.data_list = data_list
        self.config = config
        self._precompute_stats()
    
    def _precompute_stats(self):
        """预计算数据集统计信息"""
        self.area_range = [inst['actual_area_cm2'] for inst in self.data_list]
        self.point_counts = [inst['boundary_points'].shape[0] for inst in self.data_list]
        
    def __len__(self):
        return len(self.data_list)
    
    def __getitem__(self, idx):
        instance = self.data_list[idx]
        out = dict(instance)  # 浅拷贝即可

        if isinstance(out.get('target_mask', None), torch.Tensor):
            out['target_mask'] = out['target_mask'].clone()
        if isinstance(out.get('boundary_points', None), torch.Tensor):
            out['boundary_points'] = out['boundary_points'].clone()
        if isinstance(out.get('thermal_field', None), torch.Tensor):
            out['thermal_field'] = out['thermal_field'].clone()
  
        out['sample_id'] = int(idx)
        return out
    
    def get_stats(self):
        """获取数据集统计信息"""
        return {
            'total_samples': len(self.data_list),
            'area_range': (min(self.area_range), max(self.area_range)),
            'point_count_range': (min(self.point_counts), max(self.point_counts))
        }
    
def custom_collate_fn(batch):
    """自定义批处理函数 - 返回 thermal_field(输入) + target_mask(监督) + sample_id
    关键点：
    - 不在 collate 里 .cpu()（避免无意义的 CPU/GPU 来回搬运）
    - 统一 thermal_field dtype=float32，并把输入规范到 [H,W] 或 [C,H,W]
    - 可选检查 thermal_field 与 target_mask 的空间尺寸一致，避免“图像不对”
    """
    if not batch:
        return {}

    def _to_float_tensor(x):
        if torch.is_tensor(x):
            return x.to(dtype=torch.float32)
        return torch.tensor(x, dtype=torch.float32)

    def _ensure_hw_or_chw(t: torch.Tensor) -> torch.Tensor:
        """
        允许:
          [H,W] -> keep
          [H,W,1/3] -> 转成 [C,H,W]
          [C,H,W] -> keep
        """
        if t.ndim == 2:
            return t
        if t.ndim == 3:
            # HWC -> CHW
            if t.shape[-1] in (1, 3) and t.shape[0] not in (1, 3):
                return t.permute(2, 0, 1).contiguous()
            return t
        raise ValueError(f"thermal_field must be 2D/3D, got shape={tuple(t.shape)}")

    thermal_fields = []
    target_masks = []
    sample_ids = []

    for item in batch:
        sample_ids.append(int(item.get("sample_id", -1)))

        tm = item.get("target_mask", None)
        if tm is None:
            raise KeyError("Each sample must contain 'target_mask' for supervision.")
        tm = _to_float_tensor(tm)

        # 兼容极少数情况：target_mask 是 [1,H,W]
        if tm.ndim == 3 and tm.shape[0] == 1:
            tm = tm[0]
        if tm.ndim != 2:
            raise ValueError(f"target_mask must be [H,W] (or [1,H,W]), got shape={tuple(tm.shape)}")

        tf = item.get("thermal_field", None)
        if tf is None:
            # 没有 thermal_field 就用 0 占位（建议你尽量保证数据里有 thermal_field）
            tf = torch.zeros_like(tm)
        tf = _ensure_hw_or_chw(_to_float_tensor(tf))

        # ✅ 尺寸一致性检查（强烈建议保留）
        if tf.ndim == 2:
            if tf.shape != tm.shape:
                raise ValueError(f"thermal_field {tuple(tf.shape)} != target_mask {tuple(tm.shape)}")
        else:  # [C,H,W]
            if tf.shape[-2:] != tm.shape:
                raise ValueError(f"thermal_field {tuple(tf.shape)} != target_mask {tuple(tm.shape)}")

        thermal_fields.append(tf)
        target_masks.append(tm)

    return {
        "sample_id": torch.tensor(sample_ids, dtype=torch.long),
        "thermal_field": thermal_fields,
        "target_mask": target_masks
    }

class Trainer:
    def __init__(self, config, dataset_path=None):
        self.config = config
        self.network = LSTMPolicyNetwork(config).to(self.config.device)
        self.expert_sim = HIFUSimulator(config)

        self.optimizer = optim.Adam(
            self.network.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )

        # ================= 20点强对齐：网络输出维度适配 =================
        self.per_action_dim = int(getattr(self.config, "per_action_dim", 5))
        self.num_actions = int(getattr(self.config, "num_actions", 20))
        self.desired_out_dim = self.num_actions * self.per_action_dim
        self.output_adapter = None  # lazy init

        # 关键：位置输出可学习尺度（比 clamp 更容易学到正确 mm 尺度）
        domain_half = float(getattr(self.config, "simulation_domain_size", 1.0)) / 2.0
        self.pos_scale = nn.Parameter(torch.tensor(domain_half, device=self.config.device, dtype=torch.float32))
        self.optimizer.add_param_group({"params": [self.pos_scale]})
        
        # 学习率调度器 - 优化版
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, 
            mode='min', 
            factor=config.lr_scheduler_factor,  # 0.7
            patience=config.lr_scheduler_patience,  # 10
            min_lr=config.lr_scheduler_min_lr  # 1e-6
        )
        self.training_tracker = {
            "learning_rates":[],
            "epoch_losses":[],
            "validation_losses":[],
            "test_losses":[],
            "position_in_target_ratio":[],
            "duration_on_correct_ratio":[],
            "duration_off_correct_ratio":[]
        }


        self.train_data, self.data_config = load_dataset(dataset_path)

        self.visualize = Visualize(self.data_config['x_min'], self.data_config['x_max'],
                                   self.data_config['y_min'], self.data_config['y_max'])

        self.train_loader, self.val_loader, self.test_loader = self._create_data_loaders(self.train_data, val_split=config.val_split, test_split=config.test_split)
        
        os.makedirs("results", exist_ok=True)
    
    def save_expert_cache(self, cache_path="dataset/expert_cache.pkl"):
        """保存专家策略缓存到文件"""
        with open(cache_path, "wb") as f:
            pickle.dump(self.expert_cache, f)
        print(f"专家策略缓存已保存到: {cache_path}")

    def load_expert_cache(self, cache_path="dataset/expert_cache.pkl"):
        """从文件加载专家策略缓存"""
        if not os.path.exists(cache_path):
            print(f"专家策略缓存文件不存在: {cache_path}")
            self.expert_cache = {}
            return

        with open(cache_path, "rb") as f:
            self.expert_cache = pickle.load(f)

        for k, v in self.expert_cache.items():
            print(f"{k} -- {len(v)} steps")
        print(f"专家策略缓存已加载: {len(self.expert_cache)} 条记录从 {cache_path}")


    def _generate_expert_sequence(self, target_mask, idx=None, depth=0.0):
        if self.expert_sim is None:
            return []

        max_shots = int(getattr(self.config, "max_shots", 20))
        self.expert_sim.reset(depth=float(depth), target_mask=target_mask, max_shots=max_shots)

        seq = []
        done = False
        while not done:
            for _ in range(self.config.simulator_eval_max_steps):
                if self.config.simulator_use_bk and hasattr(self.expert_sim, "find_best_action_path_bk"):
                    act = self.expert_sim.find_best_action_path_bk()
                else:
                    act = self.expert_sim.find_best_action_path()

                done = self.expert_sim.step(act, idx=idx)

                pos = act["position"]
                if torch.is_tensor(pos):
                    pos = pos.detach().to("cpu").view(-1)[:3]
                else:
                    pos = torch.tensor(pos, dtype=torch.float32).view(-1)[:3]

                #  关键修复：坐标系对齐
                # - 网络侧 extract_policy() 输出是以仿真域中心为 0 的物理坐标 (mm)，范围约 [-domain/2, domain/2]
                # - 但 simulator_modified 的 action.position 很常见是“网格索引/像素坐标”(0~grid_size)
                #   例如你日志里出现 ~269, ~226 这种数，明显不在 [-50,50]。
                # 因此这里做一个自适应转换：
                #   若 |pos| 明显大于 domain_half，则认为它是索引坐标，转换为 mm：mm = idx*grid_res - domain_half
                domain_half = float(getattr(self.config, "simulation_domain_size", 1.0)) / 2.0
                grid_res = float(getattr(self.config, "grid_resolution", 1.0))
                if (pos.numel() >= 2) and (pos[:2].abs().max().item() > domain_half * 1.5):
                    pos_xy_mm = pos[:2] * grid_res - domain_half
                    pos = torch.cat([pos_xy_mm, pos[2:3]], dim=0)

                ton = act["duration_on"]
                toff = act["duration_off"]
                ton = float(ton.item()) if torch.is_tensor(ton) else float(ton)
                toff = float(toff.item()) if torch.is_tensor(toff) else float(toff)

                seq.append({
                    "position": pos.float(),
                    "duration_on": torch.tensor(ton, dtype=torch.float32),
                    "duration_off": torch.tensor(toff, dtype=torch.float32),
                })

                if done:
                    break
        return seq

    def build_expert_cache(self):
        indices = getattr(self, "fixed_indices", None)
        if not indices:
            indices = list(range(len(self.train_data)))

        print(f"🔧 Building expert cache from simulator... (samples={len(indices)})")
        self.expert_cache = {}
        for idx in tqdm(indices, desc="Caching expert seq"):
            inst = self.train_data[int(idx)]
            target_mask = inst.get("target_mask", None)
            if target_mask is None:
                continue
            if torch.is_tensor(target_mask):
                target_mask_cpu = target_mask.detach().to("cpu")
            else:
                target_mask_cpu = torch.tensor(target_mask, dtype=torch.float32)

            seq = self._generate_expert_sequence(target_mask=target_mask_cpu, idx=idx, depth=0.0)
            print(f" Sample {idx} | Expert seq length: {len(seq)}")
            if seq:
                self.expert_cache[int(idx)] = seq

        print(f" Expert cache built: {len(self.expert_cache)} samples")

        self.save_expert_cache(cache_path="dataset/expert_cache.pkl")

    def _to_device(self, batch):
        if not isinstance(batch, dict):
            return batch
        out = {}
        for k, v in batch.items():
            if torch.is_tensor(v):
                out[k] = v.to(self.config.device, non_blocking=False)
            elif isinstance(v, (list, tuple)) and len(v) > 0 and all(torch.is_tensor(x) for x in v):
                out[k] = torch.stack([x.to(self.config.device, non_blocking=False) for x in v], dim=0)
            else:
                out[k] = v
        return out
    

    def _create_data_loaders(self, train_data, val_split=0.1, test_split=0.1):
        """创建训练和验证数据加载器 - 支持变长序列"""
        # 创建自定义Dataset
        full_dataset = HIFUDataset(train_data, self.config)

        fixed_total = int(getattr(self.config, "fixed_total_samples", 50))
        seed = int(getattr(self.config, "split_seed", 42))

        if fixed_total > 0 and fixed_total < len(full_dataset):
            g = torch.Generator()
            g.manual_seed(seed)
            perm = torch.randperm(len(full_dataset), generator=g).tolist()
            fixed_indices = perm[:fixed_total]
            self.fixed_indices = list(fixed_indices)
            dataset = Subset(full_dataset, fixed_indices)
        else:
            dataset = full_dataset
            self.fixed_indices = list(range(len(full_dataset)))

        g_split = torch.Generator()
        g_split.manual_seed(seed)

        val_size = int(len(dataset) * val_split)
        test_size = int(len(dataset) * test_split)
        train_size = len(dataset) - val_size - test_size

        train_dataset, val_dataset, test_dataset = random_split(
            dataset, [train_size, val_size, test_size], generator=g_split
        )


        # ✅ 速度优化：使用更高效的DataLoader配置
        train_loader = DataLoader(
            train_dataset, 
            batch_size=self.config.batch_size, 
            shuffle=True, 
            num_workers=0,  # 保持单进程避免CUDA冲突
            pin_memory=False,  # 禁用pin_memory避免CUDA张量冲突
            collate_fn=custom_collate_fn,  # 确保使用自定义函数
            drop_last=False,  # 保留所有数据
            persistent_workers=False,  # ✅ 速度优化：禁用持久化worker
            prefetch_factor=None  # ✅ 修复：单进程模式下禁用prefetch_factor
        )
        val_loader = DataLoader(
            val_dataset, 
            batch_size=self.config.batch_size, 
            shuffle=False, 
            num_workers=0,  # 禁用多进程
            pin_memory=False,  # 修复: 禁用pin_memory
            collate_fn=custom_collate_fn,  # 确保使用自定义函数
            drop_last=False,
            persistent_workers=False,  # 禁用持久化工作进程
            prefetch_factor=None  # 禁用预取
        )

        test_loader = DataLoader(
            test_dataset, 
            batch_size=self.config.batch_size, 
            shuffle=False, 
            num_workers=0,  # 禁用多进程
            pin_memory=False,  # 修复: 禁用pin_memory
            collate_fn=custom_collate_fn,  # 确保使用自定义函数
            drop_last=False,
            persistent_workers=False,  # 禁用持久化工作进程
            prefetch_factor=None  # 禁用预取
        )

        return train_loader, val_loader, test_loader

    def extract_policy(self, policy_logits):
    
        """从网络输出中提取治疗策略参数"""
        policies = []
        B = policy_logits.size(0)
        out_dim = policy_logits.size(1)
        #print(f" Extracting policies from logits with shape: {policy_logits.shape}")

        per_action = int(getattr(self, "per_action_dim", 5))
        num_actions = int(getattr(self, "num_actions", 20))
        if out_dim < per_action * num_actions:
            num_actions = max(1, out_dim // max(1, per_action))

        min_on = float(getattr(self.config, "min_duration_on", 0.0))
        max_on = float(getattr(self.config, "max_duration_on", 1.0))
        min_off = float(getattr(self.config, "min_duration_off", 0.0))
        max_off = float(getattr(self.config, "max_duration_off", 1.0))

        default_ton = torch.full((B,), (min_on + max_on) / 2.0, device=policy_logits.device, dtype=policy_logits.dtype)
        default_toff = torch.full((B,), (min_off + max_off) / 2.0, device=policy_logits.device, dtype=policy_logits.dtype)

        for a in range(num_actions):
            seg = policy_logits[:, a * per_action:(a + 1) * per_action]  # [B, per_action]

            # ✅ 关键：tanh + 可学习尺度（更可训练、更容易对齐 mm 范围）
            if seg.size(1) >= 2:
                pos_xy = torch.tanh(seg[:, 0:2]) * self.pos_scale
            elif seg.size(1) == 1:
                pos_xy = torch.tanh(seg[:, 0:1].repeat(1, 2)) * self.pos_scale
            else:
                pos_xy = torch.zeros((B, 2), device=policy_logits.device, dtype=policy_logits.dtype)

            position_z = torch.zeros((B, 1), device=policy_logits.device, dtype=policy_logits.dtype)
            position_3d = torch.cat([pos_xy, position_z], dim=1)

            # 提取概率 (seg[2]) 作为存在的置信度 / 停止标志的反面
            if seg.size(1) >= 3:
                prob_exist = torch.sigmoid(seg[:, 2])
            else:
                prob_exist = torch.ones((B,), device=policy_logits.device, dtype=policy_logits.dtype)

            if seg.size(1) >= 5:
                ton = torch.sigmoid(seg[:, 3]) * (max_on - min_on) + min_on
                toff = torch.sigmoid(seg[:, 4]) * (max_off - min_off) + min_off
            else:
                ton = default_ton
                toff = default_toff

            policies.append({
                "position": position_3d, 
                "duration_on": ton, 
                "duration_off": toff,
                "prob_exist": prob_exist
            })

        return policies
    
    def compute_loss(self, policy_logits, batch):
        sample_ids = batch.get("sample_id", None)
        policies = self.extract_policy(policy_logits)

        B = int(policy_logits.size(0))
        num_actions = len(policies)  # T (time steps)
        
        # 1. 整理预测值: List[Dict(B)] -> Tensor(B, T, D)
        # policies[t]['position'] is [B, 3]
        pred_pos = torch.stack([p["position"] for p in policies], dim=1)     # [B, T, 3]
        pred_ton = torch.stack([p["duration_on"] for p in policies], dim=1)  # [B, T]
        pred_toff = torch.stack([p["duration_off"] for p in policies], dim=1)# [B, T]
        pred_exist = torch.stack([p["prob_exist"] for p in policies], dim=1) # [B, T]

        # 2. 准备专家数据 Tensor 和 Mask (Padding)
        # 初始化张量 (在 GPU 上)
        # expert_pos 只存储 xy 坐标 [B, T, 2]
        expert_pos = torch.zeros((B, num_actions, 2), device=policy_logits.device, dtype=torch.float32)
        expert_ton = torch.zeros((B, num_actions), device=policy_logits.device, dtype=torch.float32)
        expert_toff = torch.zeros((B, num_actions), device=policy_logits.device, dtype=torch.float32)
        mask = torch.zeros((B, num_actions), device=policy_logits.device, dtype=torch.float32)

        # 填充专家数据
        for i in range(B):
            sid = int(sample_ids[i].item())
            expert_seq = self.expert_cache.get(sid, [])
            if not expert_seq:
                continue

            # 获取该样本的有效长度，截断至 num_actions
            L = min(len(expert_seq), num_actions)
            if L == 0: continue

            # 填充当前样本的前 L 步
            for k in range(L):
                step_data = expert_seq[k]
                
                # 提取 XY 坐标，确保转换到目标设备
                pos_xy = step_data["position"].view(-1)[:2] 
                expert_pos[i, k] = pos_xy.to(expert_pos.device, non_blocking=True)
                
                # 填充时间
                expert_ton[i, k] = float(step_data["duration_on"])
                expert_toff[i, k] = float(step_data["duration_off"])
                
                # 设置掩码
                mask[i, k] = 1.0

        # 3. 批量计算 Loss (Vectorized)
        # Position Loss: 预测的 pos 取前两维 [B, T, 2] vs 专家 [B, T, 2]
        # reduction='none' 保持 [B, T, 2] 形状以便应用 mask
        #print("Computing position loss...")
        #print(f" Predicted positions shape: {pred_pos[..., :2]}")
        #print(f" Expert positions shape: {expert_pos}")
        pos_dist = F.smooth_l1_loss(pred_pos[..., :2], expert_pos, reduction='none') 
        pos_loss_per_step = pos_dist.mean(dim=-1) # 在坐标维度(2)上平均 -> [B, T]

        # Time Loss (预留)
        ton_loss_per_step = F.l1_loss(pred_ton, expert_ton, reduction='none')
        toff_loss_per_step = F.l1_loss(pred_toff, expert_toff, reduction='none')

        # Existence Loss (BCE)
        # mask is the ground truth for existence (1 for exist, 0 for padding)
        exist_loss = F.binary_cross_entropy(pred_exist, mask)

        # 4. 应用 Mask 并聚合
        valid_steps = mask.sum()
        
        # 避免除零
        if valid_steps < 1e-4:
             return 0.5 * exist_loss # 如果没有有效步，只优化存在概率

        # 计算加权平均 Loss: 只有存在的步才计算位置和时间损失
        pos_loss = (pos_loss_per_step * mask).sum() / valid_steps
        ton_loss = (ton_loss_per_step * mask).sum() / valid_steps
        toff_loss = (toff_loss_per_step * mask).sum() / valid_steps

        # 应用 Loss 权重
        # 增加 exist_loss 的权重，让网络学会何时停止
        final_loss = pos_loss + 0.1 * exist_loss + 0.1 * ton_loss + 0.1 * toff_loss
        
        # print(f"Losses: Pos={pos_loss.item():.4f}, Exist={exist_loss.item():.4f}")
        return final_loss 

        # Print debug info (optional, less spammy than per-sample print)
        # print(f"  📝 Imitation Batch Loss | Steps: {int(valid_steps)} | Pos: {pos_loss.item():.6f}")
        return final_loss


    def _compute_metrics(self, policy_logits, batch):
        """计算评估指标"""
        metrics = {}
        policies = self.extract_policy(policy_logits)
        batch_size = policy_logits.size(0)
        total_positions_in_target = 0
        duration_on_correct = 0
        duration_off_correct = 0
        total_positions = 0
        for i in range(batch_size):
            target_mask = batch['target_mask'][i]  # [H, W]
            for policy in policies:
                pos = policy['position'][i]  # [3]
                x_idx = int((pos[0] + self.config.simulation_domain_size / 2) / self.config.grid_resolution)
                y_idx = int((pos[1] + self.config.simulation_domain_size / 2) / self.config.grid_resolution)

                # 边界检查
                x_idx = max(0, min(x_idx, target_mask.size(0) - 1))
                y_idx = max(0, min(y_idx, target_mask.size(1) - 1))

                if target_mask[x_idx, y_idx] >= 0.5:
                    total_positions_in_target += 1
                total_positions += 1

                duration_on = policy['duration_on'][i]
                duration_off = policy['duration_off'][i]
                if duration_on >= self.config.min_duration_on and duration_on <= self.config.max_duration_on:
                    duration_on_correct  += 1  # 持续时间不合理，增加损失
                if duration_off >= self.config.min_duration_off and duration_off <= self.config.max_duration_off:
                    duration_off_correct += 1  # 冷却时间不合理，增加损失
    
        metrics['position_in_target_ratio'] = total_positions_in_target / total_positions if total_positions > 0 else 0.0
        metrics['duration_on_correct_ration'] = duration_on_correct / total_positions if total_positions > 0 else 0.0
        metrics['duration_off_correct_ration'] = duration_off_correct / total_positions if total_positions > 0 else 0.0
        return metrics

    def _save_checkpoint(self, epoch):
        """保存模型检查点"""
        checkpoint_path = os.path.join(
            self.config.model_save_path, 
            f"model_epoch_{epoch}.pth"
        )
        os.makedirs(self.config.model_save_path, exist_ok=True)
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict()
        }, checkpoint_path)
        print(f"模型检查点已保存: {checkpoint_path}")

    def evaluate(self, data_loader):
        """评估模型性能"""
        self.network.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="Evaluating"):
                outputs,_ = self.network(target_masks=batch['target_mask'], thermal_fields=batch['thermal_field'])
                loss = self.compute_loss(outputs, batch)
                
                total_loss += float(loss.item())

                num_batches += 1
        
        avg_loss = total_loss /  max(1, num_batches)
        
        return avg_loss

    def train(self, num_epochs=None, batch_size=None):
        """训练模型"""
        if num_epochs is None:
            num_epochs = self.config.num_epochs
        if batch_size is None:
            batch_size = self.config.batch_size

        self.training_tracker.setdefault("epoch_losses", [])
        self.training_tracker.setdefault("validation_losses", [])
        self.training_tracker.setdefault("test_losses", [])
        
        for epoch in range(num_epochs):
            self.network.train()
            epoch_loss = 0.0
            batch_count = 0

            for batch in tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
                #print(f"Training on batch len {len(batch['thermal_field'])} ")
          
                self.optimizer.zero_grad(set_to_none=True)
                outputs, _ = self.network(target_masks=batch['target_mask'], thermal_fields=batch['thermal_field'])
                
                # 计算损失
                loss = self.compute_loss(outputs, batch)
                
                # 反向传播和优化
                loss.backward()

                max_norm = float(getattr(self.config, "max_grad_norm", 5.0))
                if max_norm and max_norm > 0:
                    params = list(self.network.parameters())
                    if self.output_adapter is not None:
                        params += list(self.output_adapter.parameters())
                    params += [self.pos_scale]
                    torch.nn.utils.clip_grad_norm_(params, max_norm)

                self.optimizer.step()
                
                epoch_loss += float(loss.item())
                batch_count += 1
                print(f"Batch {batch_count} | loss: {loss.item():.6f} | epoch_loss: {epoch_loss / batch_count:.6f}")
            
            train_loss = epoch_loss / max(1, batch_count)
            print(f'Epoch {epoch+1}/{num_epochs} | train(mean): {train_loss:.6f}')
    
            val_loss = self.evaluate(self.val_loader)
            test_loss = self.evaluate(self.test_loader)
    
            self.training_tracker["epoch_losses"].append(train_loss)
            self.training_tracker["validation_losses"].append(val_loss)
            self.training_tracker["test_losses"].append(test_loss)
            self.training_tracker["learning_rates"].append(self.optimizer.param_groups[0]['lr'])
            print(f'  Validation Loss: {val_loss:.6f} | Test Loss: {test_loss:.6f} | Learning Rate: {self.training_tracker["learning_rates"][-1]:.6f}')
            
            # 更新学习率调度器
            self.scheduler.step(train_loss)

            self.visualize.visualize_training_data(self.training_tracker, save_path="results/training_progress.png")

            # 保存检查点
            if (epoch + 1) % self.config.checkpoint_interval == 0:
                self._save_checkpoint(epoch + 1)

if __name__ == "__main__":
    config = Config()
    config.num_epochs = 1000
    config.batch_size = 8
    config.val_split = 0.1
    config.test_split = 0.1
    config.simulator_eval_max_steps = 20

    # ================= 20点强对齐训练关键参数 =================
    config.num_actions = config.max_shots
    config.per_action_dim = 5
    config.align_steps = 20

    #  imitation loss 权重：先用 10（太大可能不稳，太小看不出下降）
    config.imitation_pos_weight = 1.0

    config.fixed_total_samples = 200
    config.split_seed = getattr(config, "split_seed", 42)

    config.enable_imitation = True

    #  备用弱监督 loss 的 softmin 参数（即使 fallback 也更可学）
    config.softmin_tau = 20.0
    config.pos_loss_weight = 1.0

    #  默认每 5 轮跑一次 simulator 对齐评估（太频繁会拖慢训练）
    config.enable_simulator_eval = True
    config.simulator_eval_every = 5
    trainer = Trainer(config, dataset_path="dataset/training_data.pkl")

    #trainer.build_expert_cache()
    trainer.load_expert_cache(cache_path="dataset/expert_cache.pkl")

    trainer.train(num_epochs=config.num_epochs)