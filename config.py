import torch
import pathlib
import sys

# 导入parameters模块
root = pathlib.Path(__file__).resolve().parents[0]
if str(root) not in sys.path:
    sys.path.insert(0, str(root))
import parameters as params

class Config:
    """配置类 - 存储所有项目参数"""
    
    def __init__(self):
        # ==================== 数据生成参数 ====================
        self.grid_resolution = 0.2  # 0.2mm分辨率（进一步降低精度以减少网格尺寸）
        self.simulation_domain_size = 100.0  # ✅ 修复：匹配JSON数据范围：80.0 -> 100.0，覆盖完整肿瘤区域
        self.num_boundary_points = 20
        self.hifu_input_center_x = 243.0  # HIFU输入中心坐标
        self.hifu_input_center_y = 242.0  # HIFU输入中心坐标
        self.hifu_input_height = 177.0  # HIFU输入高度
        self.hifu_input_width = 178.0   # HIFU输入宽度
        from utils import calculate_grid_size
        self.grid_size = calculate_grid_size(self.simulation_domain_size, self.grid_resolution)
        print(f"✅ 最终网格尺寸: {self.grid_size}x{self.grid_size}")
    
        # ==================== 网络结构参数 - 修复版 ====================
        self.input_size = 64  # 预处理后的特征维度：128+64+64+64+128=448
        self.hidden_size = 256  # ✅ 修复：与模型文件兼容：128 -> 256
        self.output_size = 100  # x, y, z, t_on, t_off, termination
        self.num_lstm_layers = 2  # ✅ 修复：与模型文件兼容：1 -> 2
        self.progress_input_dim = 5  # ✅ 新增：进度输入维度
        self.dropout = 0.2  # Dropout率
        
        # ==================== 物理约束参数 ====================
        self.max_duration_on = 0.8     # 最大加热时间 (s)
        self.max_duration_off = 2    # 最大冷却时间 (s)
        # 添加最小值约束
        self.min_duration_on = 0.25    # 最小有效加热时间 (s) 
        self.min_duration_off = 1    # 最小冷却时间 (s) - 防止过热累积
        self.default_duration_on = 0.5    # 最小有效加热时间 (s) 
        self.default_duration_off = 1.2    # 最小冷却时间 (s) - 防止过热累积
        
        # ==================== 训练参数 - 速度优化版 ====================
        self.learning_rate = 1e-4  # ✅ 速度优化：提高学习率 1e-5 -> 2e-5，加快收敛
        self.weight_decay = 1e-6   # 保持权重衰减
        self.batch_size = 8       # ✅ 速度优化：增加批次大小 8 -> 16，提高GPU利用率
        self.num_epochs = 100       # 保持训练轮数
        self.gamma = 0.99          # 折扣因子
        
        # ✅ 新增：训练速度优化参数
        self.ppo_epochs = 2        # ✅ 速度优化：减少PPO更新轮数 4 -> 2
        
        # ✅ PPO 开关
        self.use_ppo = True
        self.imitation_pos_weight = 1.0 # IL Loss 权重
        
        self.debug_frequency = 100 # ✅ 速度优化：减少调试输出频率 50 -> 100
        self.memory_cleanup_frequency = 100  # ✅ 速度优化：减少内存清理频率 50 -> 100
        
        # ✅ 新增：高级速度优化参数
        self.gradient_accumulation_steps = 2  # ✅ 速度优化：梯度累积步数，减少更新频率
        self.use_mixed_precision = True       # ✅ 速度优化：启用混合精度训练
        self.compile_model = True             # ✅ 速度优化：启用模型编译（PyTorch 2.0+）
        
        # ==================== 强化学习参数 - 数值稳定性优化版 ====================
        # ✅ 优化：更保守的PPO参数，防止训练初期不稳定
        self.entropy_coef = 0.001  # ✅ 进一步减少熵正则化：0.005 -> 0.001
        self.value_coef = 0.1      # ✅ 进一步降低价值损失系数：0.3 -> 0.1
        self.ppo_clip = 0.05       # ✅ 更严格的裁剪范围：0.1 -> 0.05
        self.gae_lambda = 0.95     # GAE参数
        # ✅ 优化梯度裁剪参数
        self.grad_clip_norm = 5.0  # ✅ 进一步增加梯度裁剪阈值：1.0 -> 5.0
        self.grad_clip_enabled = True  # 是否启用梯度裁剪
        self.simulator_use_bk = False  # ✅ 优化：禁用备用策略计算，减少计算开销
        # ==================== LSTM序列优化参数 ====================
        # ✅ 优化梯度累积参数
        self.gradient_accumulation_steps = 2  # ✅ 减少累积步数：4 -> 2，提高更新频率
        self.gradient_accumulation_enabled = True  # 是否启用梯度累积
        
        # ✅ 新增LSTM序列参数 - 优化序列长度减少action数量
        self.max_sequence_length = 5   # ✅ 减少最大序列长度：8->5，减少action数量
        self.min_sequence_length = 2   # ✅ 减少最小序列长度：3->2，减少action数量
        self.sequence_overlap = 1      # ✅ 减少序列重叠：2->1，减少action数量
        # 学习率调度参数
        self.lr_scheduler_patience = 10  # 学习率调度耐心值
        self.lr_scheduler_factor = 0.5   # 学习率衰减因子
        self.lr_scheduler_min_lr = 1e-6  # 最小学习率
        
        # 早停参数优化
        self.early_stopping_patience = 30  # 增加早停耐心值
        self.early_stopping_min_delta = 0.0005  # 降低最小改善阈值
        
        # 数据增强参数
        self.use_data_augmentation = True  # 启用数据增强
        self.noise_scale = 0.01           # 噪声尺度
        self.rotation_range = 5.0         # 旋转范围（度）
        # ==================== LSTM状态管理参数 ====================
        self.max_episode_length = 50      # ✅ 减少最大episode长度：100->50，减少50%的action数量
        self.memory_decay_factor = 0.95   # 记忆衰减因子
        self.reset_threshold = 0.3        # 状态重置阈值
        self.quality_threshold = 0.7      # 质量阈值
        self.lstm_state_persistence = True # 启用LSTM状态持久化
        
        # ==================== 发射参数 ====================
        self.min_shots = 1        # 最小发射次数（增加到50）
        self.max_shots = 20        # 最大发射次数
        
        # ==================== C函数参数 ====================
        self.thermal_threshold = 56.0  # 温度治疗有效阈值 (摄氏度) - 医学标准阈值
        self.thermal_safety_limit = 50.0  # 正常组织温度安全限制 (摄氏度) - 非治疗区域
        self.min_coverage_rate = 0.90 # 最小覆盖率要求
        
        
        # ==================== 物理参数 ====================
        self.thermal_diffusivity = 0.001  # 热扩散系数
        self.T0 = params.T0               # 从parameters导入基础体温
        self.sigma_xy = params.SIGMA_XY   # 从parameters导入横向扩散参数
        self.sigma_z = params.SIGMA_Z     # 从parameters导入纵向扩散参数
        

        # 损失函数物理参数
        self.rho_cp = 1000.0 * 4000.0    # 密度×比热容 (J/m³·K)
        self.kappa = 0.5                  # 热导率 (W/m·K)
        self.w = 0.1                      # 灌注系数 (W/m³·K)
        self.alpha_acoustic = 0.1         # 声吸收系数
        
        # ==================== 路径参数 ====================
        self.model_save_path = './models/'
        self.log_save_path = './logs/'
        self.results_save_path = './results/'
        self.checkpoint_interval = 10    # 检查点保存间隔
        
        # ==================== 设备参数 ====================
        # 使用utils.py的统一设备管理
        from utils import get_device, get_device_from_config
        self.device = get_device()  # 默认设备
        self.training_devices = [1, 2, 3, 4]  # 训练设备
        self.num_workers = 4              # 数据加载器工作进程数
        self.val_split = 0.1              # 验证集比例
        self.test_split = 0.1             # 测试集比例
        # ==================== 可视化参数 ====================
        self.figure_size = (12, 5)      # 图像大小
        self.figure_dpi = 150         # 图像DPI
        self.save_visualization = True             # 是否保存可视化结果
        

        # 物理约束权重参数
        self.bhte_weight = 0.001          # BHTE方程权重
        self.boundary_weight = 0.0005     # 边界条件权重
        self.initial_weight = 0.0001      # 初始条件权重
        self.coupling_weight = 0.0002     # 耦合约束权重
        # ✅ 优化：训练初期更保守的权重配置 - 进一步降低
        self.coverage_weight = 0.9      # 进一步降低覆盖率权重，避免初期损失过大
        self.safety_weight = 1.0       # 降低安全性权重，避免过度惩罚
        self.efficiency_weight = 0.05    # 进一步降低效率权重，专注基础学习
        self.physics_weight = 0.02      # 进一步降低物理约束权重
        self.biological_weight = 0.1    # 进一步降低生物约束权重
        self.distribution_weight = 0.02  # 进一步降低分布权重
      
    
    def validate_grid_parameters(self):
        """验证网格参数的有效性"""
        errors = []
    
        # 检查网格分辨率
        if self.grid_resolution <= 0:
            errors.append(f"网格分辨率必须为正数: {self.grid_resolution}")
    
        # 检查域大小
        if self.simulation_domain_size <= 0:
            errors.append(f"仿真域大小必须为正数: {self.simulation_domain_size}")
    
        # 检查网格尺寸计算
        from utils import calculate_grid_size
        calculated_grid_size = calculate_grid_size(self.simulation_domain_size, self.grid_resolution)
        if calculated_grid_size != self.grid_size:
            errors.append(f"网格尺寸计算不一致: 计算值={calculated_grid_size}, 配置值={self.grid_size}")
    
        # 检查网格尺寸合理性
        if self.grid_size < 10 or self.grid_size > 1000:
            errors.append(f"网格尺寸不合理: {self.grid_size} (建议范围: 10-1000)")
    
        if errors:
            print("网格参数验证失败:")
            for error in errors:
                print(f"  - {error}")
            return False
        else:
            print("✓ 网格参数验证通过")
            return True
    
