# HIFU 方案仿真与训练

在仓库根目录安装 Python 依赖。以下 CPU 检查使用了 Windows、Python 3.8.10 和 PyTorch 2.0.1。

```powershell
python -m pip install -r requirements.txt
$env:CUDA_VISIBLE_DEVICES = "-1"
$env:MPLBACKEND = "Agg"
python -X utf8 -c "from config import Config; from data_generator import TumorDataGenerator; print(TumorDataGenerator(Config()).generate_training_instance()['target_mask'].shape)"
```

| 入口 | 用途和前置条件 |
| --- | --- |
| `python data_generator.py` | 生成 200 个合成样本及分布图，写入 `dataset/`。CPU 环境请重新生成数据，历史数据可能包含 CUDA 张量。 |
| `python train.py` | 使用 `dataset/training_data.pkl` 预训练 LSTM，有兼容的专家缓存时从 `dataset/expert_cache.pkl` 加载。默认跑 1000 轮。 |
| `python train_rl.py` | 使用同一数据集和兼容的预训练权重进行 HIFU PPO 微调。默认查找 `models/model_epoch_300.pth`。 |
| `python evaluate.py` | 默认加载 `dataset/training_data.pkl` 的第一个样本及 `models/model_epoch_300.pth`，将结果保存至 `evaluation_results/`。 |
| `python train_ppo.py` 或 `bash start.sh` | 运行 Gymnasium 的 CartPole 示例，依赖 `gymnasium`。Windows 可直接使用 Python 命令。 |
| `python fit_heating_curve.py --train` | 用本地 `docs/功率升温数据-深度.xlsx` 重新拟合加热参数。仿真可直接读取现有的 `docs/heating_params.json`。 |

直接执行 `network.py` 和 `simulator.py` 的示例使用了旧的参数调用方式。

GitHub 仓库包含源码与仿真运行参数。训练数据、专家缓存、模型权重、原始实验资料和运行输出需在本地准备。仅加载来源可信的 Pickle 数据和 PyTorch 检查点。

## 项目代码索引（简要说明）
说明的文件：
- utils.py
- parameters.py
- config.py
- data_generator.py
- visualize.py
- visualize_gaussian_results.py
- simulator.py
- fit_heating_curve.py
- network.py
- train.py
- evaluate.py
- README.md（项目级别说明，保留）
- 其它：start.sh（启动脚本）和 dataset, models, tracker 等目录（数据与输出）

---


# 4. 核心模块详解

## 4.1 强化学习层（PPO + LSTM）

### 4.1.1 LSTM 策略网络（`network.py`）

```python
class LSTMPolicyNetwork(nn.Module):
    """LSTM 策略网络 - 递归生成治疗序列"""
    def __init__(self, config):
        self.input_size = config.input_size      # 默认 64（预处理后特征）
        self.hidden_size = config.hidden_size    # 默认 256
        self.output_size = config.output_size    # 默认 100（20 组 × 每组 5 个量）
        self.num_lstm_layers = config.num_lstm_layers  # 默认 2
        # 预处理模块 + LSTM + 策略头（线性层：'0' -> '3' -> '5'）
```

核心功能：
- 状态管理：每次前向计算初始化 LSTM 隐藏状态。
- 动作生成：输出治疗参数组，按 5 维/组编码（x、y、发射置信度、加热时长、冷却时长），总计 `output_size=100` 对应 20 组候选动作。
- 策略优化：网络供预训练器和 PPO 微调训练器使用。

输入/输出约定：
- 输入为 `thermal_fields` 和 `target_masks`，每个样本为 `[H, W]` 温度场和目标掩码。
- 输出 `policy_logits: [B, output_size]` 和 `value: [B, 1]`。

依赖与配置：使用 `Config` 提供的 `input_size/hidden_size/output_size/num_lstm_layers/dropout`。

---

### 4.1.2 训练器（`train.py`）

```python
class Trainer:
    def __init__(self, config, dataset_path=None):
        self.network = LSTMPolicyNetwork(config)
        self.optimizer = Adam(...)
        self.scheduler = ReduceLROnPlateau(...)
```

核心功能：
- 数据加载：`HIFUDataset` + `custom_collate_fn` 处理变长边界点，统一到 CPU，避免 CUDA pin-memory 冲突。
- 损失计算：
  - 位置损失：将输出位置映射到掩码索引，与目标区域最近点距离最小化。
  - 时间损失：`t_on/t_off` 与配置区间偏差的 ReLU 惩罚。
- 指标计算：位置落在目标区域比例、t_on/t_off 合规比例。
- 训练流程：`train/evaluate/test`，支持检查点保存与学习率调度。

注意：`train.py` 执行预训练，HIFU PPO 微调入口为 `train_rl.py`。

---

## 4.2 数据生成模块（`data_generator.py`）

核心功能：
- 随机肿瘤生成：`generate_random_tumor_shape` 生成平滑多边形顶点，控制面积与中心位置。
- 掩码生成：`generate_target_mask` 基于顶点填充得到肿瘤二值掩码。
- 边界点：`generate_boundary_points` 从掩码提取轮廓并转物理坐标（附 z=0）。
- 实例与数据集：`generate_training_instance`、`generate_dataset`、`save_dataset`、`load_dataset`。

输入/输出：
- 实例字段：`boundary_points`(Tensor[N,3])、`target_mask`(Tensor[H,W])、`vertices`(np[N,2])、`actual_area_cm2`、`center`。

---

## 4.3 可视化模块（`visualize.py`）

核心功能：
- 温度场/峰值场：`visualize_tumor_treatment_temperature_field` 使用 `imshow+pcolormesh` 保持坐标映射正确，叠加治疗点。
- 数据可视化：`visualize_tumor_data` 展示顶点、掩码、边界点；`visualize_batch` 批量样本。
- 训练曲线：`visualize_training_data` 绘制损失、学习率与指标。
- 治疗点与路径：`visualize_tumor_treatment_positions`、`visualize_treatment_path`。

坐标约定：通过 `extent=[x_min,x_max,y_min,y_max]` 保证物理坐标与图像一致；`to_cpu` 转换为 numpy。

---

## 4.4 仿真器模块（`simulator.py`）

核心功能：
- 温度曲线：`A_t(voltage,t,ton,toff)` 加热/冷却指数模型，参数来自 `parameters.py` 或 JSON。
- 热扩散：`apply_thermal_diffusion_smoothing` 卷积近似扩散。
- 单/多点温度场：`single_point_temperature_field`、`multi_point_temperature_field` 累加贡献并维护峰值场。
- CEM43 剂量：`multi_point_cem43` 梯形积分方式累计剂量。
- 安全与覆盖率：`calculate_safety_violation_T`、`calculate_treatment_completion_T` 基于温度阈值（安全 50°C、覆盖 56°C）。
- HIFUSimulator：环境交互（`reset/find_best_action_path/step/save_treatment_plan_result/visualize_treatment_sequence`）。

输入/输出：二维场均为 `[H,W]` 张量，点集为 `(x,y,z, t_on, t_off)` 列表，设备统一通过 `utils` 管理。

---

## 4.5 参数管理（`parameters.py`）

核心功能：
- 常量：`T0=37`、`SIGMA_XY/SIGMA_Z`、`K_R/K_COOL/DELTA_T_MAX` 等。
- 预设：`TREATMENT_PRESETS`、`get_treatment_params`。
- 拟合参数：`reload_heating_params/get_heating_params` 从 `docs/heating_params.json` 加载不同电压的加热参数。

---

## 4.6 配置管理（`config.py`）

核心功能：
- 网格与域：`grid_resolution/simulation_domain_size/grid_size`（统一由 `utils.calculate_grid_size` 计算）。
- 网络与训练：`input_size/hidden_size/output_size/num_lstm_layers/dropout/batch_size/num_epochs`。
- 强化学习参数：`ppo_clip/entropy_coef/value_coef/gae_lambda` 与梯度裁剪、混合精度等训练优化选项。
- 可视化/路径：图像大小与保存目录；设备与数据加载设定。

---

## 4.7 训练脚本（`train.py`）

训练流程：
1. 数据加载：`load_dataset -> HIFUDataset -> DataLoader`（自定义 `collate_fn`）。
2. 前向与损失：网络输出 `policy_logits`，解析为 20 组候选动作，计算位置/时间损失与指标。
3. 调度与检查点：`ReduceLROnPlateau` 与 `torch.save` 模型权重。

---

## 4.8 评估脚本（`evaluate.py`）

核心功能：
- `HIHUPlanEvaluator`：坐标转换（HIFU 输入 ↔ 物理 ↔ 网格），脚本默认从合成数据集读取样本。也可使用类的方法读取区域 JSON，生成掩码并调用仿真器。

---

## 4.9 加热曲线拟合（`fit_heating_curve.py`）

核心功能：
- `FitModel(ton,toff)`：以可训练参数 `K_R/K_COOL/DELTA_T_MAX` 拟合实测温度数据。
- `train_heating_curve/plot_center_curve/plot_heating_curve`：训练与绘图，输出至 `docs/`。

---

## 4.10 工具模块（`utils.py`）

核心功能：
- 设备管理与张量转换：`get_device/ensure_tensor/to_cpu/to_device`。
- 网格：`calculate_grid_size/create_uniform_grid` 统一生成物理坐标网格与范围。

---

## 4.11 高斯结果可视化（`visualize_gaussian_results.py`）

核心功能：加载仿真与评估结果，绘制最终温度/剂量场与颜色条；输出到 `output/` 与 `evaluation_results/`。

---

## 4.12 启动脚本（`start.sh`）

核心功能：设置可见 GPU 并运行 `train_ppo.py` 的 CartPole 示例。
