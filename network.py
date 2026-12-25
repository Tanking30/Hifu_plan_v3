import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class InputPreprocessor(nn.Module):
    """输入预处理模块 - 只处理 thermal_field"""

    def __init__(self, config):
        super().__init__()
        self.config = config

        # thermal_field 像素编码器：每个像素(每通道) -> 64
        # 改进：引入坐标卷积思想 (Coordinate Encoding)
        # 输入维度 3: (thermal_value, x_coord, y_coord)
        self.pixel_encoder = nn.Sequential(
            nn.Linear(3, 32),   # 每个像素 -> 32
            nn.ReLU(),
            nn.Linear(32, 64),  # -> 64
            nn.ReLU(),
            nn.Dropout(config.dropout)
        )

        # 是否做归一化（建议开）
        self.use_zscore = bool(getattr(config, "thermal_use_zscore", True))

    @staticmethod
    def _to_bchw(x: torch.Tensor) -> torch.Tensor:
        """
        统一 thermal_field 到 [B,C,H,W]
        支持输入:
          [B,H,W] -> [B,1,H,W]
          [B,1,H,W] -> keep
          [B,C,H,W] -> keep
          [H,W] -> [1,1,H,W] (容错)
        """
        if x.ndim == 2:
            x = x.unsqueeze(0).unsqueeze(0)
        elif x.ndim == 3:
            x = x.unsqueeze(1)
        elif x.ndim == 4:
            pass
        else:
            raise ValueError(f"thermal_field must be 2D/3D/4D, got shape={tuple(x.shape)}")
        return x

    def forward(self, thermal_field: torch.Tensor) -> torch.Tensor:
        """
        thermal_field: [B,H,W] or [B,1,H,W] or [B,C,H,W]
        return: [B,64]
        """
        device = next(self.parameters()).device
        x = thermal_field.to(device=device, dtype=torch.float32)
        x = self._to_bchw(x)  # [B,C,H,W]

        B, C, H, W = x.shape

        #  推荐：每个样本做 z-score，避免不同样本量纲差异导致“图像不对/训练不稳”
        if self.use_zscore:
            mean = x.mean(dim=(2, 3), keepdim=True)
            std = x.std(dim=(2, 3), keepdim=True).clamp_min(1e-6)
            x = (x - mean) / std
        else:
            # 如果你明确 thermal_field 已经是 [0,1]，可以用 clamp
            x = torch.clamp(x, 0.0, 1.0)

        # 构建坐标网格 [B, 2, H, W]
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, H, device=device),
            torch.linspace(-1, 1, W, device=device),
            indexing='ij'
        )
        grid = torch.stack([grid_x, grid_y], dim=0).unsqueeze(0).expand(B, -1, -1, -1) # [B, 2, H, W]
        
        # 拼接坐标信息: [B, 1+2, H, W] = [B, 3, H, W]
        x = torch.cat([x, grid], dim=1)

        # 逐像素编码：把 [B, C, H, W] -> [B, H*W, C] -> pixel_encoder -> [B, H*W, 64]
        x_flat = x.permute(0, 2, 3, 1).reshape(B, -1, 3) # [B, H*W, 3]
        feat = self.pixel_encoder(x_flat)                # [B, H*W, 64]
        
        # 使用 Masked Pooling (或者简单的 Mean Pooling)
        # 通过 Mean Pooling，网络可以学会计算一阶矩(重心)、二阶矩(分散度)等
        # 例如：PixelEncoder 输出 x*mask, y*mask，Mean 之后就是重心
        feat = feat.mean(dim=1)                          # [B, 64]
        return feat


class LSTMPolicyNetwork(nn.Module):
    """LSTM策略网络 - 只输入 thermal_field"""

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.input_preprocessor = InputPreprocessor(config)

        # 关键：input_size 必须等于 preprocessor 输出维度(64)
        # 如果你的 config.input_size 不是 64，会直接 shape mismatch
        assert int(config.input_size) == 64, f"config.input_size must be 64, got {config.input_size}"

        self.lstm = nn.LSTM(
            input_size=config.input_size,  # 64
            hidden_size=config.hidden_size,
            num_layers=config.num_lstm_layers,
            dropout=config.dropout if config.num_lstm_layers > 1 else 0,
            batch_first=True
        )

        self.policy_head = nn.ModuleDict({
            '0': nn.Linear(config.hidden_size, config.hidden_size // 2),
            '3': nn.Linear(config.hidden_size // 2, config.hidden_size // 4),
            '5': nn.Linear(config.hidden_size // 4, config.output_size)  # num_actions*per_action_dim
        })

        # PPO: Value Head (Critic)
        self.value_head = nn.ModuleDict({
            '0': nn.Linear(config.hidden_size, config.hidden_size // 2),
            '3': nn.Linear(config.hidden_size // 2, config.hidden_size // 4),
            '5': nn.Linear(config.hidden_size // 4, 1)  # State Value
        })
        
        # PPO: Trainable Log Standard Deviation
        # 初始化为 -0.5 (std ≈ 0.6)
        self.log_std = nn.Parameter(torch.ones(config.output_size) * -0.5)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LSTM):
            for name, param in module.named_parameters():
                if 'weight' in name:
                    nn.init.orthogonal_(param, gain=1.0)
                elif 'bias' in name:
                    nn.init.constant_(param, 0)
    '''
    def forward(self, target_mask, **kwargs):
        """前向传播
        只需要接收 target_mask
        """
        # 确保输入与模型在同一 device
        device = next(self.parameters()).device
        target_mask = target_mask.to(device)

        batch_size = target_mask.shape[0]

        # 标准化输入
        target_mask_normalized = torch.clamp(target_mask, 0.0, 1.0)

        # 单步输入，但保留序列维度
        preprocessed_input = self.input_preprocessor(target_mask_normalized)
        lstm_input = preprocessed_input.unsqueeze(1)  # [B, 1, F]

        lstm_out, _ = self.lstm(lstm_input)

        x = lstm_out[:, -1, :]  # [B, hidden]
        x = F.relu(self.policy_head['0'](x))
        x = F.relu(self.policy_head['3'](x))
        policy_logits = self.policy_head['5'](x)

        return policy_logits
    '''
    def forward(self, thermal_fields: list, target_masks: list, **kwargs):
        """
        前向传播
        thermal_fields: list of [H,W] or [1,H,W] or [C,H,W]
        target_masks: list of [H,W] or [1,H,W] or [C,H,W]
        return: policy_logits: [B, output_size]
        """
        thermal_field = torch.stack(thermal_fields, dim=0)
        target_mask = torch.stack(target_masks, dim=0)

        device = next(self.parameters()).device
        thermal_field = thermal_field.to(device=device)

        masked_thermal_field = thermal_field * torch.clamp(target_mask, 0.0, 1.0)

        B = thermal_field.shape[0]

        # 预处理得到 [B,64]
        preprocessed = self.input_preprocessor(masked_thermal_field)  # [B,64]

        # LSTM 仍按单步序列喂入（[B,1,64]）
        lstm_in = preprocessed.unsqueeze(1)                    # [B,1,64]
        lstm_out, _ = self.lstm(lstm_in)

        x = lstm_out[:, -1, :]                                 # [B,hidden]
        
        # Actor Path
        a = F.relu(self.policy_head['0'](x))
        a = F.relu(self.policy_head['3'](a))
        policy_logits = self.policy_head['5'](a)               # [B, output_size]
        
        # Critic Path
        v = F.relu(self.value_head['0'](x))
        v = F.relu(self.value_head['3'](v))
        value = self.value_head['5'](v)                        # [B, 1]

        return policy_logits, value

    


if __name__ == "__main__":
    from config import Config

    config = Config()
    config.input_size = 64  # 必须对齐
    print("测试 LSTMPolicyNetwork(thermal_field only)...")

    net = LSTMPolicyNetwork(config).to(config.device)
    net.eval()

    batch_size = 8
    grid_size = int(config.simulation_domain_size / config.grid_resolution)

    #  只输入 thermal_field
    thermal_field = torch.ones(batch_size, grid_size, grid_size, device=config.device)

    with torch.no_grad():
        logits = net(thermal_field=thermal_field)

    print("policy_logits shape:", logits.shape)
