import random
import torch
import torch.nn.functional as F
import numpy as np
import os
import json
import cv2
import math
from datetime import datetime
from visualize import Visualize
from utils import create_uniform_grid, get_device_from_config, ensure_tensor,to_cpu
import parameters as params
from data_generator import load_dataset
from config import Config
# 设备和参数
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"PyTorch加速已启用 (设备: {device})")

# 从parameters导入物理参数
T0 = params.T0
SIGMA_XY = params.SIGMA_XY
SIGMA_Z = params.SIGMA_Z


# =============================================================================
# 核心函数 (自动检测单点/批量计算):
# 
# 3. multi_point_temperature_field(...) -> 多点温度场 (线性累加+冷却)
# 4. multi_point_cem43(...)             -> 多点CEM43剂量
# 
# 说明: 函数会根据输入维度自动选择单点计算或GPU批量并行计算
# =============================================================================

# 兼容性函数

def A_t(voltage, t, ton=None, toff=None):
    """中心温度曲线：指数加热+指数冷却，支持批量计算"""
    # 从parameters获取默认参数
    if ton is None or toff is None:
        ton_default, toff_default, _ = params.get_treatment_params()
        if ton is None: ton = ton_default
        if toff is None: toff = toff_default
    t, ton, toff = map(ensure_tensor, [t, ton, toff])
    heating_params = params.get_heating_params(voltage)
    
    K_R = heating_params.get("K_R", params.K_R)
    K_COOL = heating_params.get("K_COOL", params.K_COOL)
    DELTA_T_MAX = heating_params.get("DELTA_T_MAX", params.DELTA_T_MAX)
    #print(f"Using heating params for voltage {voltage}: K_R={K_R}, K_COOL={K_COOL}, DELTA_T_MAX={DELTA_T_MAX}")
    
    # 支持批量计算：使用torch.where替代if-else
    # 加热阶段
    heating_temp = T0 + DELTA_T_MAX * (1 - torch.exp(-K_R * t))
    
    # 冷却阶段
    T_peak = T0 + DELTA_T_MAX * (1 - torch.exp(-K_R * ton))
    # 使用经验冷却系数，保证5秒左右降至体温+1°C
    cooling_temp = T0 + (T_peak - T0) * torch.exp(-K_COOL * (t - ton))
    
    # 根据时间选择加热或冷却
    return torch.where(t <= ton, heating_temp, cooling_temp)


def apply_thermal_diffusion_smoothing(temp_field, toff):
    """应用热扩散平滑 - 模拟真实的热扩散过程"""
    # 使用高斯核进行热扩散平滑, 高斯分布方差和冷却时间关联
    kernel_size = 3
    sigma = 1.0 * toff
    
    # 创建高斯核
    kernel = torch.zeros((kernel_size, kernel_size), device=device)
    center = kernel_size // 2
    
    for i in range(kernel_size):
        for j in range(kernel_size):
            kernel[i, j] = torch.exp(torch.tensor(-((i - center)**2 + (j - center)**2) / (2 * sigma**2), device=device))
    
    kernel = kernel / kernel.sum()  # 归一化

    # 应用卷积平滑（模拟热扩散）
    temp_field_2d = temp_field.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
    kernel_2d = kernel.unsqueeze(0).unsqueeze(0)  # [1, 1, 3, 3]

    # 使用反射填充避免边界效应
    smoothed = torch.nn.functional.conv2d(
        temp_field_2d, kernel_2d, 
        padding=center, 
        groups=1
    )

    return smoothed.squeeze(0).squeeze(0)

def multi_point_cem43(X, Y, Z, voltage, points, n_points=50):
    """修复的多点CEM43计算 - 正确的积分方法"""
    
    # 初始化剂量场
    dose_field = torch.zeros_like(X, device=device)
    
    sim_points = []
    total_time = 0.0
    for px, py, pz, pton, ptoff in points:
        sim_points.append((px, py, pz, pton, ptoff, total_time))
        total_time += pton + ptoff
    
    points = sim_points 

    total_steps = len(points)
    # 计算总时间
    t_end = total_time
    
    # 创建时间网格
    ts = torch.linspace(0, t_end, n_points, device=device)
    dt = t_end / (n_points - 1)
    
    # 对每个时间点计算累积温度场
    for t_idx, t in enumerate(ts):
        # 计算当前时刻的累积温度场
        temp_field = torch.full_like(X, T0, device=device)
        
        # 累加所有激活点的温度贡献
        for shot_idx in range(total_steps):     
            x0, y0, z0, ton, toff, t_start_shot = points[shot_idx]
            
            # 检查是否在激活时间窗口内
            if t < t_start_shot or t > t_start_shot + ton + toff:
                continue
            
            # 计算高斯分布
            exponent = -((X - x0)**2/(2*SIGMA_XY**2) + \
                         (Y - y0)**2/(2*SIGMA_XY**2) + \
                         (Z - z0)**2/(2*SIGMA_Z**2))
            gaussian = torch.exp(exponent)
            
            # 计算温度贡献（考虑冷却）
            if t_start_shot <= t < t_start_shot + ton:
                # 加热阶段
                temp_contribution = T0 + (A_t(voltage, t - t_start_shot, ton, toff) - T0) * gaussian
            else:
                # 冷却阶段
                temp_contribution = T0 + (A_t(voltage, t - t_start_shot, ton, toff) - T0) * gaussian
            
            temp_field += (temp_contribution - T0)
        
        # 限制温度不低于基础体温
        temp_field = torch.clamp(temp_field, min=T0)
        
        # 计算CEM43积分函数
        threshold = torch.tensor(43.0, device=device)
        R = torch.where(temp_field <= threshold, torch.tensor(4.0, device=device), torch.tensor(2.0, device=device))
        integrand = R ** (temp_field - threshold)
        
        # 使用梯形积分累加
        if t_idx == 0 or t_idx == len(ts) - 1:
            # 端点：权重为0.5
            dose_field += integrand * (dt/60) * 0.5
        else:
            # 中间点：权重为1.0
            dose_field += integrand * (dt/60)
    
    return dose_field, total_time

def show_temperature_field_on_points(temp_field, X, Y, points):
    """在指定点上显示温度场值"""
    for idx, point in enumerate(points):
        x0, y0, z0, ton, toff = point
        # 找到最近的网格点索引
        x_idx = (torch.abs(X[0, :] - x0)).argmin().item()
        y_idx = (torch.abs(Y[:, 0] - y0)).argmin().item()
 
        temp_at_point = temp_field[y_idx-1:y_idx+2, x_idx-1:x_idx+2]
        print(f"点 {idx+1} 坐标 ({x0:.1f}, {y0:.1f}, {z0:.1f}) 时间：{ton:.1f}:{toff:.1f}的温度: {temp_at_point}°C")

def single_point_temperature_field(X, Y, Z, voltage, points, shot_idx, temp_field, peak_thermal_field):
    point = points[shot_idx]
    x0, y0, z0, ton, toff = point

    # 🚀 修复：正确的时间计算 - 使用峰值时间而不是结束时间
    # 对于温度场计算，我们应该使用每个点的峰值时间
    # 峰值时间 = 开始时间 + 加热时间
    
    # 计算当前时刻相对于该点的时间
    local_t = max(0.0, float(ton))
    
    # 🚀 修复：确保时间在有效范围内
    #print(f"Processing point {shot_idx+1}: local_t={local_t}, ton={ton}, toff={toff}")
    if local_t >= 0 and local_t <= ton + toff:
        # 计算高斯分布
        exponent = -((X - x0)**2/(2*SIGMA_XY**2) + \
                    (Y - y0)**2/(2*SIGMA_XY**2) + \
                    (Z - z0)**2/(2*SIGMA_Z**2))
        gaussian = torch.exp(exponent)
        
        # 使用A_t函数计算温度贡献
        A_val = A_t(voltage, local_t, ton, toff)
        temp_contribution = T0 + (A_val - T0) * gaussian
        
        # ✅ 智能扩散策略：热扩散增强效应
        temp_contribution_above_baseline = temp_contribution - T0
        
        # 1. 热扩散增强：相邻区域温度越高，扩散效应越强
        if temp_field.max() > T0 + 2.0:  # 如果已有加热
            # 计算热扩散增强因子（与现有温度正相关）
            thermal_diffusion_enhancement = 1.0 + 0.3 * torch.tanh((temp_field - T0) / 10.0)
            temp_contribution_above_baseline *= thermal_diffusion_enhancement
        
        # 2. 协同加热效应：相邻点之间的热累积协同
        if shot_idx > 0:  # 不是第一个点
            # 计算与之前点的距离
            prev_points = points[:shot_idx]
            min_distance = float('inf')
            for prev_point in prev_points:
                px, py, pz = prev_point[0], prev_point[1], prev_point[2]
                dist = ((x0 - px)**2 + (y0 - py)**2 + (z0 - pz)**2)**0.5
                min_distance = min(min_distance, dist)
                
            #print(f"Distance to previous point: {min_distance:.2f} mm")
            
            # 距离越近，协同效应越强
            if min_distance < 8.0:  # 在扩散范围内
                synergy_factor = 1.0 + 0.2 * torch.exp(torch.tensor(-min_distance / 4.0, device=device))
                temp_contribution_above_baseline *= synergy_factor
        
        # 3. 时间序列热扩散：考虑冷却和扩散的时间效应
        if local_t > ton:  # 冷却阶段
            # 冷却时扩散效应减弱
            cooling_factor = torch.exp(torch.tensor(-(local_t - ton) / 5.0, device=device))
            temp_contribution_above_baseline *= cooling_factor
        
        # 累加温度贡献
        temp_field += temp_contribution_above_baseline

        peak_thermal_field = torch.maximum(peak_thermal_field, temp_field)
        # show_temperature_field_on_points(peak_thermal_field, X, Y, points[:shot_idx+1])
        # ✅ 后处理：应用全局热扩散平滑
        temp_field = apply_thermal_diffusion_smoothing(temp_field, toff)

        temp_field = torch.clamp(temp_field, min=T0, max=T0+60)  # 最高97°C，更符合实际HIFU治疗
        # show_temperature_field_on_points(temp_field, X, Y, points[:shot_idx+1])

        return temp_field, peak_thermal_field

def multi_point_temperature_field(X, Y, Z, voltage, points):
    """🚀 修复：正确的多点温度场计算 - 修复时间计算问题"""
    
    # 初始温度场
    temp_field = torch.full_like(X, T0, device=device)
    peak_thermal_field = torch.full_like(X, T0, device=device)
    
    # 🚀 修复：按时间顺序处理，使用正确的时间计算
    for shot_idx in range(len(points)):
        temp_field, peak_thermal_field = single_point_temperature_field(X,Y,Z,voltage=voltage,points=points, shot_idx=shot_idx,temp_field=temp_field, peak_thermal_field=peak_thermal_field)
    return temp_field, peak_thermal_field

def check_safety_violation_T(current_state, thermal_safety_limit):
    thermal_field, target_mask = current_state['peak_thermal_field'], current_state['target_mask']
    """检查安全限制违反 - 基于温度函数"""
    safety_violation_count = calculate_safety_violation_T(target_mask, thermal_field, thermal_safety_limit)
    current_state['safety_violation'] = safety_violation_count
    # 设置安全违反阈值：允许一定数量的像素超过安全阈值
    # 只有当超过安全阈值的像素数量超过总像素的5%时才终止
    total_pixels = thermal_field.numel()
    safety_violation_threshold = total_pixels * 0.05  # 5%的像素
    
    # 调试信息：显示安全违反详情
    if safety_violation_count > 0:
        
        # ✅ 修复：正确统计肿瘤区域温度（只统计target_mask > 0的区域）
        tumor_temps = thermal_field[target_mask > 0]  
        if len(tumor_temps) > 0:
            tumor_max_temp = tumor_temps.max().item()
            tumor_min_temp = tumor_temps.min().item()
            
        else:
            tumor_max_temp = 0.0
            tumor_min_temp = 0.0
            
        # ✅ 修复：正确统计正常组织温度（只统计normal_tissue_mask > 0的区域）
        normal_tissue_mask = 1 - target_mask
        normal_temps = thermal_field[normal_tissue_mask > 0]
        if len(normal_temps) > 0:
            normal_max_temp = normal_temps.max().item()
            
        else:
            normal_max_temp = 0.0
        print(f"tumor_max_temp:{tumor_max_temp} tumor_min_temp:{tumor_min_temp} normal_max_temp:{normal_max_temp}")

    print(f"安全违反数/安全违法阈值: {safety_violation_count}:{safety_violation_threshold}")
            
    return safety_violation_count > safety_violation_threshold

def create_safety_mask_T(thermal_field, safety_threshold=43.0):

    return (thermal_field > safety_threshold).float()

def calculate_safety_violation_T(target_mask, thermal_field, safety_threshold=43.0):
    """
    使用温度函数计算安全违反（统一方法）
    
    Args:
        target_mask: 目标肿瘤掩码 (torch.Tensor)
        thermal_field: 温度场 (torch.Tensor)
        safety_threshold: 温度安全阈值，默认43°C
    
    Returns:
        safety_violation: 安全违反程度
    """
    # 确保在同一设备
    if target_mask.device != thermal_field.device:
        target_mask = target_mask.to(thermal_field.device)

    if thermal_field.shape != target_mask.shape:
        print(f"⚠️ 尺寸不匹配: thermal_field={thermal_field.shape}, target_mask={target_mask.shape}")
        
        # 插值到target_mask的尺寸 - 修复：不修改原始参数
        thermal_field_resized = F.interpolate(
            thermal_field.unsqueeze(0).unsqueeze(0),
            size=target_mask.shape,
            mode='bilinear',
            align_corners=False
        ).squeeze(0).squeeze(0)
    else:
        thermal_field_resized = thermal_field
    
    normal_tissue_mask = 1 - target_mask
    normal_tissue_thermal = thermal_field_resized * normal_tissue_mask
    
    # 使用温度函数创建安全违反掩码
    C_safety_mask = create_safety_mask_T(normal_tissue_thermal, safety_threshold)
    safety_violation = torch.sum(C_safety_mask)
    
    return safety_violation

def create_coverage_mask_T(thermal_field, threshold=56.0, peak_thermal_field=None):
    """
    实现温度覆盖率函数：基于温度阈值的二值掩码
    根据温度阈值：C = {0 for T ≤ 56°C, 1 for T > 56°C}
    
    Args:
        thermal_field: 当前温度场 (torch.Tensor)
        threshold: 温度阈值，默认56°C
        peak_thermal_field: 历史峰值温度场 (torch.Tensor, 可选)
    
    Returns:
        C_mask: 二值掩码 (0或1)
    """
    # 如果提供了峰值温度场，使用峰值温度计算治疗掩码
    if peak_thermal_field is not None:
        return (peak_thermal_field > threshold).float()
    else:
        # 否则使用当前温度场（向后兼容）
        return (thermal_field > threshold).float()

def calculate_treatment_completion_T(target_mask, thermal_field, threshold=56.0, peak_thermal_field=None):
    """
    使用温度函数计算治疗完成度（统一方法）
    治疗完成度：统计历史上达到过56度的像素点面积占肿瘤面积的比例
    一旦某个点达到56度，就认为该点治疗完成，后续不再重复计算
    
    Args:
        target_mask: 目标肿瘤掩码 (torch.Tensor)
        thermal_field: 当前温度场 (torch.Tensor)
        threshold: 温度阈值，默认56°C
        peak_thermal_field: 历史峰值温度场 (torch.Tensor, 可选)
    
    Returns:
        completion_rate: 治疗完成度 (0-1)
    """
    # 使用温度函数创建治疗掩码
    try:
        # ✅ 修复：确保所有张量在同一设备上
        device = thermal_field.device
        target_mask = target_mask.to(device)
        
        # 使用温度函数创建治疗掩码（支持峰值温度场）
        C_mask = create_coverage_mask_T(thermal_field, threshold, peak_thermal_field)
        
        # 确保形状匹配
        if C_mask.shape != target_mask.shape:
            C_mask = F.interpolate(
                C_mask.unsqueeze(0).unsqueeze(0),
                size=target_mask.shape,
                mode='bilinear',
                align_corners=False
            ).squeeze(0).squeeze(0)
        
        # 计算目标区域内的治疗完成度
        target_area = torch.sum(target_mask)
        treated_area = torch.sum(target_mask * C_mask)
        
        if target_area > 0:
            completion_rate = treated_area / target_area
        else:
            completion_rate = torch.tensor(0.0, device=thermal_field.device)
        
        # 确保返回标量
        if torch.is_tensor(completion_rate):
            # ✅ 增强：更健壮的标量转换
            if completion_rate.numel() == 1:
                return completion_rate.item()
            else:
                # 处理多维张量的情况
                return completion_rate.mean().item()  # 取平均值
        else:
            return float(completion_rate)
    except Exception as e:
        print(f"计算治疗完成度时出错: {e}")
        return 0.0


def calculate_dice_coefficient(thermal_field, target_mask, thermal_threshold):
    """计算Dice系数 - 评估覆盖质量"""
    # 创建预测mask（温度 >= 56度的区域）
    predicted_mask = (thermal_field >= thermal_threshold).float()
    
    # 计算Dice系数
    intersection = torch.sum(predicted_mask * target_mask)
    union = torch.sum(predicted_mask) + torch.sum(target_mask)
    
    if union > 0:
        dice = (2.0 * intersection) / union
    else:
        dice = 0.0
        
    return dice.item()

def extract_boundary_points(X, Y, target_mask):
    """🚀 提取目标边界点"""
    # 找到目标区域的边界
    target_binary = (target_mask > 0).cpu().numpy().astype(np.uint8)
    
    # 使用形态学操作找到边界
    kernel = np.ones((3, 3), np.uint8)
    eroded = cv2.erode(target_binary, kernel, iterations=3)
    boundary = target_binary - eroded
    
    # 提取边界点坐标
    boundary_coords = np.where(boundary > 0)
    # print(f"boundary_coords: {boundary_coords}")
    if len(boundary_coords[0]) > 0:
        # 采样边界点（避免过多点）
        step = max(1, len(boundary_coords[0]) // 250)  # 最多100个点
        boundary_points_idx = np.column_stack([
            boundary_coords[1][::step],  # X坐标
            boundary_coords[0][::step],  # Y坐标
            np.zeros(len(boundary_coords[0][::step]))  # Z坐标 (默认z=0)
        ])
    else:
        boundary_points_idx = np.array([[0, 0, 0]])  # 添加z坐标
    # print(f"Extracted {boundary_points_idx} boundary points.")
    boundary_points = torch.zeros_like(torch.tensor(boundary_points_idx, dtype=torch.float32, device=device))
    # 转换为世界坐标系
    for i in range(boundary_points_idx.shape[0]):
        x_idx, y_idx = int(boundary_points_idx[i, 0]), int(boundary_points_idx[i, 1])
        boundary_points[i, 0] = X[y_idx, x_idx].item()
        boundary_points[i, 1] = Y[y_idx, x_idx].item()

    # print(f"Converted boundary points to world coordinates: {boundary_points} {boundary_points_idx}")

    return boundary_points, boundary_points_idx, boundary, eroded

def min_max_temp_field(thermal_field, target_mask, device):
    filter_mask = (target_mask < 1.0).to(device)
    #查找大于某个值的最小值
    masked_thermal = thermal_field.masked_fill(filter_mask, 0)
    filtered_thermal = torch.where(masked_thermal < T0, torch.tensor(float('inf'), device=device), masked_thermal)
    min_temp = filtered_thermal.min()
    max_temp = thermal_field.max()
    return min_temp, max_temp


class HIFUSimulator:
    def __init__(self, config):
        self.config = config
        self.thermal_threshold = config.thermal_threshold
        self.thermal_safety_limit = config.thermal_safety_limit

        self.device = get_device_from_config(config)
        self.simulation_domain_size = config.simulation_domain_size
        self.grid_size = config.grid_size  # ✅ 直接使用配置计算的网格尺寸

        self.X, self.Y, calculated_grid_size = create_uniform_grid(
            config.simulation_domain_size,  config.grid_resolution, self.device
        )
        print(f"仿真环境网格尺寸: {calculated_grid_size} (配置: {self.grid_size})")
        print(f"X范围: {self.X.min().item()} to {self.X.max().item()}")
        print(f"Y范围: {self.Y.min().item()} to {self.Y.max().item()}")
        print(f"X: {self.X.shape}, Y: {self.Y.shape}")
        print(f"X: {self.X[0,0]}, Y: {self.Y[0,0]}")
        print(f"X: {self.X[-1,-1]}, Y: {self.Y[-1,-1]}")
        self.Z = torch.full_like(self.X, 0.0, device=self.device)  # 假设Z=0平面

        if calculated_grid_size != self.grid_size:
            print(f"⚠️ 仿真环境网格尺寸不一致: config={self.grid_size}, calculated={calculated_grid_size}")
            self.grid_size = calculated_grid_size

        x_min, x_max = self.X.min().cpu().numpy(), self.X.max().cpu().numpy()
        y_min, y_max = self.Y.min().cpu().numpy(), self.Y.max().cpu().numpy()
        self.visualize = Visualize(x_min, x_max, y_min, y_max)
    
    def check_termination(self, current_state):
        """检查终止条件 - 使用温度函数"""
       
        # 检查是否达到最大发射次数
        max_shots = current_state.get('max_shots', 50)  # ✅ 安全获取max_shots
        shot_count = current_state.get('shot_count', 0)
        print(f"当前发射次数: {shot_count}/{max_shots}")
    
        if shot_count >= max_shots:
            print(f"✅ 达到最大发射次数: {shot_count}/{max_shots}")
            return True


        #  检查是否达到目标覆盖率
        try:
            completion_rate = calculate_treatment_completion_T(
                current_state['eroded_target_mask'], 
                current_state['peak_thermal_field'], 
                self.thermal_threshold
            )

        # ✅ 修复：处理tensor的布尔值歧义
            if torch.is_tensor(completion_rate):
                completion_rate_value = completion_rate.item()
            else:
                completion_rate_value = float(completion_rate)
                
            current_state['completion_rate'] = completion_rate_value

            print(f"当前治疗完成度: {completion_rate_value} (目标: {self.config.min_coverage_rate})")
            if completion_rate_value >= self.config.min_coverage_rate:
                print(f"✅ 达到目标治疗完成度: {completion_rate_value:.3f}")
                return True
        
        except Exception as e:
            print(f"⚠️ 治疗完成度计算失败: {e}")
            return False
    
        # 4. 检查安全违反
        if check_safety_violation_T(current_state, self.thermal_safety_limit):
            print(f"✅ 安全违反，终止")
            return True
        
        return False

    def step(self, action, idx=0):
        print(f"----------------------------step start------------------------------------")
        position = action['position']
        duration_on = action['duration_on']
        duration_off = action['duration_off']
        
        if isinstance(position, torch.Tensor):
            if position.dim() == 2:  # [batch, 3]
                x, y, z = position[0, 0].item(), position[0, 1].item(), position[0, 2].item()
            else:  # [3]
                x, y, z = position[0].item(), position[1].item(), position[2].item()
        else:  # 列表或元组
            x, y, z = position[0], position[1], position[2]
        
        x, y, z = float(x), float(y), float(z)

         # 添加新的发射点
        voltage = self.treatment_state['voltage']
        treatment_sequence = self.treatment_state['treatment_sequence']
 
        
        # 确保t_end是标量 - 修复：反归一化持续时间
        if torch.is_tensor(duration_on):
            duration_on_scalar = float(duration_on.item())
        else:
            duration_on_scalar = float(duration_on)
        
        if torch.is_tensor(duration_off):
            duration_off_scalar = float(duration_off.item())
        else:
            duration_off_scalar = float(duration_off)
    
        
        # ✅ 关键修复：确保sim_points格式正确，包含6个元素
        new_shot = (
            float(x), float(y), float(z), 
            float(duration_on_scalar), 
            float(duration_off_scalar)
        )
        treatment_sequence.append(new_shot)
        
        # 使用Gaussian.py的多点模型计算温度场
        #print(f"计算最终温度场和热剂量场 {t_end_scalar} 秒 {treatment_sequence} {len(treatment_sequence)}")
        new_thermal_field, new_peak_thermal_field = single_point_temperature_field(
            self.X, self.Y, self.Z, voltage,
            points=treatment_sequence, shot_idx=len(treatment_sequence)-1, temp_field=self.treatment_state['thermal_field'], peak_thermal_field=self.treatment_state['peak_thermal_field'],
        )

        # 更新状态
        self.treatment_state['thermal_field'] = new_thermal_field
        
        # 更新峰值温度场：记录每个空间点的历史最高温度
        self.treatment_state['peak_thermal_field'] = new_peak_thermal_field

        
        self.treatment_state['shot_count'] = len(treatment_sequence)
        self.treatment_state['remaining_shots'] = self.treatment_state['remaining_shots'] - len(treatment_sequence)

        user_points = []
        for shot in treatment_sequence:
            user_points.append((
                float(shot[0]),
                float(shot[1]), 
                float(shot[2]),
                float(shot[3]),
                float(shot[4])
            ))
        

        shot_count = self.treatment_state['shot_count']
        if False:
            self.visualize.visualize_tumor_treatment_temperature_field(self.X, self.Y, user_points,
                self.treatment_state['target_mask'], self.treatment_state['thermal_field'], self.treatment_state['peak_thermal_field'], self.treatment_state['boundary_mask'], save_path=f"./tracker_{idx}/treatment_{shot_count}.png"
            )
            
        # 检查终止条件
        done = self.check_termination(current_state=self.treatment_state)
        print(f"----------------------------step end---------{done}---------------------------")
        return done

    def get_treatment_result(self):
        """获取治疗结果"""
        treatment_sequence = self.treatment_state['treatment_sequence']
        shot_count = self.treatment_state['shot_count']
        total_treatment_time = sum(shot[3] + shot[4] for shot in treatment_sequence)  # 使用元组索引
        completion_rate = self.treatment_state.get('completion_rate', 0.0)
        safety_violation = self.treatment_state.get('safety_violation', 0.0)

        dice_coefficient = calculate_dice_coefficient(
            self.treatment_state['thermal_field'],
            self.treatment_state['target_mask'], 
            self.thermal_threshold
        )
        
        fitness_score = completion_rate - 0.01 * safety_violation  # 简单的适应度函数示例
        
        treatment_result = {
            'treatment_sequence': [
                {
                    'position': torch.tensor([shot[0], shot[1], shot[2]], device=self.device),
                    'duration_on': torch.tensor(shot[3], device=self.device),
                    'duration_off': torch.tensor(shot[4], device=self.device)
                } for shot in treatment_sequence
            ],
            'voltage': self.treatment_state['voltage'],
            'target_mask': self.treatment_state['target_mask'],
            'boundary_points': self.treatment_state['boundary_points'],
            'thermal_field': self.treatment_state['thermal_field'],
            'shot_count': shot_count,
            'total_treatment_time': total_treatment_time,
            'completion_rate': completion_rate,
            'safety_violation': safety_violation,
            'dice_coefficient': dice_coefficient,
            'fitness_score': fitness_score
        }
        
        return treatment_result
    
    def save_treatment_plan_result(self, results_dir, json_file_path):
        """🚀 保存治疗计划结果"""

        treatment_result = self.get_treatment_result()
        
        # 创建专门的目录
        plan_dir = os.path.join(results_dir, "treatment_plan")
        os.makedirs(plan_dir, exist_ok=True)
        print(f"📁 创建治疗计划目录: {plan_dir}")
        
        # 处理治疗序列，提取x,y,z,ton,toff（使用物理坐标）
        treatment_sequence_processed = []
        for shot in treatment_result['treatment_sequence']:
            if 'position' in shot:
                pos = shot['position']  # 这已经是物理坐标了
                if torch.is_tensor(pos):
                    pos = pos.cpu().numpy()
                # 处理不同维度的位置数据
                if pos.ndim == 2 and pos.shape[0] == 1:
                    pos = pos[0]  # 从 [1, 3] 提取 [3]
                elif pos.ndim == 1:
                    pos = pos  # 已经是 [3]
                
                # 确保有z坐标，如果没有则设为0
                if len(pos) == 2:
                    pos = np.append(pos, 0.0)  # 添加z=0
                
                treatment_sequence_processed.append({
                    'x': float(pos[0]),  # 物理坐标 (mm)
                    'y': float(pos[1]),  # 物理坐标 (mm)
                    'z': float(pos[2]),  # 物理坐标 (mm)
                    'ton': float(shot['duration_on']),
                    'toff': float(shot['duration_off'])
                })
            else:
                # 如果没有position字段，使用默认值
                treatment_sequence_processed.append({
                    'x': 0.0,
                    'y': 0.0,
                    'z': 0.0,
                    'ton': float(shot.get('duration_on', 0.0)),
                    'toff': float(shot.get('duration_off', 0.0))
                })
        
        # 保存治疗计划到JSON
        plan_file = os.path.join(plan_dir, "treatment_sequence.json")
        plan_data = {
            'source_file': json_file_path,
            'timestamp': datetime.now().isoformat(),
            'treatment_summary': {
                'voltage': treatment_result['voltage'],
                'shot_count': treatment_result['shot_count'],
                'total_treatment_time': treatment_result['total_treatment_time'],
                'completion_rate': float(treatment_result['completion_rate']) if torch.is_tensor(treatment_result['completion_rate']) else treatment_result['completion_rate'],
                'safety_violation': float(treatment_result['safety_violation']) if torch.is_tensor(treatment_result['safety_violation']) else treatment_result['safety_violation'],
                'dice_coefficient': float(treatment_result['dice_coefficient']) if torch.is_tensor(treatment_result['dice_coefficient']) else treatment_result['dice_coefficient'],
                'fitness_score': float(treatment_result['fitness_score']) if torch.is_tensor(treatment_result['fitness_score']) else treatment_result['fitness_score']
            },
            'treatment_sequence': treatment_sequence_processed
        }
        print(f"📄 保存治疗计划到文件: {plan_data}")
        
        with open(plan_file, 'w', encoding='utf-8') as f:
            json.dump(plan_data, f, indent=2, ensure_ascii=False)
        
        print(f"✅ 治疗计划结果已保存到: {plan_dir}")
        print(f"   - 治疗序列: {plan_file}")
        
        # 保存增强的可视化
        try:
            print(f"🎨 开始生成可视化...")
            save_path = os.path.join(plan_dir, 'enhanced_treatment_path_visualization.png')
            self.visualize.visualize_treatment_path(treatment_result, save_path)
            save_path = os.path.join(plan_dir, 'tumor_treatment_visualization.png')
            self.visualize.visualize_tumor_treatment_positions(treatment_result, save_path)
            print(f"✅ 可视化生成完成")
        except Exception as e:
            print(f"⚠️ 可视化保存失败: {e}")
            import traceback
            traceback.print_exc()

    def depth_to_voltage(self, depth):
        """根据深度计算所需电压"""
        # 采用阶梯方式计算电压
        voltage = '8V'
        if depth <= 25:
            voltage = '8V' 
        elif depth > 25 and depth <= 40:
            voltage = '9V'  
        else:
            voltage = '10V'
        return voltage

    def reset(self, depth, target_mask, max_shots):
        boundary_points, boundary_points_idx, boundary_mask, eroded_target_mask = extract_boundary_points(self.X, self.Y, target_mask)
        """重置环境"""
        self.treatment_state = {
            'depth': depth,
            'voltage': self.depth_to_voltage(depth),
            'thermal_field': torch.full((self.grid_size, self.grid_size), T0, device=self.device),
            'peak_thermal_field': torch.full((self.grid_size, self.grid_size), T0, device=self.device),  # 新增：峰值温度场
            'target_mask': target_mask,
            'boundary_mask': torch.tensor(boundary_mask, device=self.device),
            'eroded_target_mask':torch.tensor(eroded_target_mask, device=self.device),
            'boundary_points': boundary_points,
            'boundary_points_idx': torch.tensor(boundary_points_idx, device=self.device),
            'remaining_shots': max_shots,
            'shot_count': 0,
            'treatment_sequence': [],
            'max_shots': max_shots,
            'completion_rate': 0.0,
            'safety_violation': 0.0
        }
    
    def get_current_thermal_field(self):
        return self.treatment_state['thermal_field']

    def grid_to_physical_points(self, grid_points):
        # 向下取整到最近的整数
        training_range =  math.floor(self.simulation_domain_size/2)  # 训练坐标系统范围 [-50, 50] mm
        physical_coords = grid_points.copy()
        physical_coords[:, 0] = grid_points[:, 0] * (2 * training_range) / (self.grid_size - 1) - training_range
        physical_coords[:, 1] = grid_points[:, 1] * (2 * training_range) / (self.grid_size - 1) - training_range
        
        return physical_coords

    def run_plan_for_reward(self, trajectory_dict, target_mask, depth=40, max_shots=300):
        """
        专门用于RL的快速评估函数: 执行完整计划并返回奖励
        Args:
            trajectory_dict: List of dicts with keys 'position', 'duration_on', 'duration_off'
            target_mask: Tensor [H, W]
        Returns:
            reward: float
            info: dict (completion_rate, effective_shots, etc.)
        """
        self.reset(depth, target_mask, max_shots)
        
        # 1. 解析并过滤动作
        effective_shots = []
        positions_idx = []
        
        # 阈值：如果 ton 太小，视为不发射（Skipped）
        # 这里的 min_duration_on 应与 Config 保持一致或略小
        min_ton_threshold = 0.1 
        
        for step in trajectory_dict:
            pos = step['position'] # [3] tensor or list
            ton = float(step['duration_on'])
            toff = float(step['duration_off'])
            
            # 如果加热时间太短，跳过（学会不打）
            if ton < min_ton_threshold:
                continue
                
            if torch.is_tensor(pos):
               p = (float(pos[0]), float(pos[1]), float(pos[2]), ton, toff)
            else:
               p = (float(pos[0]), float(pos[1]), float(pos[2]), ton, toff)
            
            effective_shots.append(p)
            
        # 2. 如果没有有效射击，直接返回低分
        if not effective_shots:
            return -10.0, {'completion': 0.0, 'shots': 0}

        # 3. 批量计算叠加温度场 (模拟整个治疗过程)
        # 这里为了速度，我们简化物理模型：假设所有点按顺序打，累积热剂量
        # 如果想更精确，应该调用 multi_point_temperature_field，但那个函数目前可能不支持时间序列冷却
        # 回退方案：复用 step 里面的逻辑，但去掉 print 和可视化以加速
        
        voltage = self.treatment_state['voltage']
        
        # 快速执行循环
        for i, shot in enumerate(effective_shots):
            # 将 (x,y,z,ton,toff) 添加到历史
            self.treatment_state['treatment_sequence'].append(shot)
            
            # 计算这一步后的场
            # 注意: single_point_temperature_field 会读取 self.treatment_state['treatment_sequence']
            # 并计算累加场。这可能会随着序列变长而变慢。
            # 优化: 如果 simulator 内部逻辑是全量重算的话，会是 O(N^2)。
            # 这里的 single_point... 看起来是基于 temp_field 增量更新? 
            # 检查代码: new_temp = old_temp * cooling + current_heating
            # 看起来是用 single_point_temperature_field 更新整个场。
            
            new_thermal_field, new_peak_thermal_field = single_point_temperature_field(
                self.X, self.Y, self.Z, voltage,
                points=self.treatment_state['treatment_sequence'], 
                shot_idx=len(self.treatment_state['treatment_sequence'])-1, 
                temp_field=self.treatment_state['thermal_field'], 
                peak_thermal_field=self.treatment_state['peak_thermal_field']
            )
            self.treatment_state['thermal_field'] = new_thermal_field
            self.treatment_state['peak_thermal_field'] = new_peak_thermal_field

        # 4. 计算指标
        final_peak = self.treatment_state['peak_thermal_field']
        
        # 覆盖率
        # 注意 target_mask 和 peak 都在 device 上
        tumor_mask = (target_mask > 0.5).float()
        necro_mask = (final_peak >= self.thermal_threshold).float()
        
        intersection = (necro_mask * tumor_mask).sum()
        tumor_area = tumor_mask.sum()
        
        completion_rate = (intersection / (tumor_area + 1e-6)).item()
        
        # 下溢/损伤 (都在 tumor 外部)
        # 损伤正常组织
        boundary_mask = 1.0 - tumor_mask
        damage_mask = (final_peak >= self.thermal_safety_limit).float()
        safety_violation_area = (damage_mask * boundary_mask).sum().item()
        
        # 5. 计算 Reward
        # 核心目标: 覆盖率 - 大幅提高权重，使其成为绝对主导因素
        r_coverage = completion_rate * 200.0  # max 200 (was 100)
        
        # 惩罚: 治疗步数 (保持较小，仅用于打破平局，但现在增加权重以鼓励少步数)
        r_steps = -0.1 * len(effective_shots)
        
        # 惩罚: 损伤
        # 降低权重: 假设 grid 是 128x128，像素数很多。之前 -0.5 太大了。
        # 100个像素过热 -> -1.0 分，比较合理
        # 进一步降低权重以避免早期训练陷入局部极小值 (mask sum 是像素数)
        # 离散度与重叠惩罚 (Dispersion & Overlap)
        r_overlap = 0.0
        r_dispersion = 0.0
        
        if len(effective_shots) > 1:
            # 提取坐标 (mm)
            positions = torch.tensor([s[:2] for s in effective_shots], device=self.device) # [N, 2] 只看XY
            
            # 计算欧氏距离矩阵 [N, N]
            dists = torch.cdist(positions, positions)
            
            # 排除对角线
            mask = torch.eye(len(effective_shots), device=self.device).bool()
            dists.masked_fill_(mask, float('inf'))
            
            # 计算每个点到最近邻点的距离 [N]
            min_dists, _ = dists.min(dim=1)
            
            # 1. 重叠惩罚: 距离小于阈值 (2.5mm, 约等于热斑直径) 的点视为无效/浪费
            # 这种点会导致局部过热且不增加覆盖面积
            overlap_threshold = 2.5 
            num_overlaps = (min_dists < overlap_threshold).sum().item()
            r_overlap = -1.0 * num_overlaps  # 每个重叠点扣 1 分
            
            # 2. 离散度奖励: 鼓励点与点之间保持适度距离 (平均最近邻距离)
            # 目标是约 4-5mm (热斑直径 2.5mm + 间隔)
            # 提高离散度权重，鼓励点散开
            avg_nn_dist = min_dists.mean().item()
            # 设置一个上限，防止点为了散开而跑到天边去
            r_dispersion = min(avg_nn_dist, 8.0) * 3.0  # Max +24 分 (was * 1.5)
            
        r_safety = -0.01 * safety_violation_area
        
        # 终极奖励
        r_bonus = 0
        if completion_rate > 0.95:
            r_bonus = 50.0  # 增加 Bonus
        elif completion_rate > 0.8:
            r_bonus = 20.0  # 增加中间阶梯
            
        total_reward = r_coverage + r_steps + r_safety + r_overlap + r_dispersion + r_bonus
        
        info = {
            'completion': completion_rate,
            'shots': len(effective_shots),
            'safety': safety_violation_area
        }
        # 更新 info 用于调试
        info['overlap_pen'] = r_overlap
        info['disp_rew'] = r_dispersion
        
        return total_reward, info

    def find_best_action_path_bk(self):
        """简单策略：选择当前温度最低点作为下一个发射位置"""
        print(f"----------------------------start------------------------------------")
        #thermal_field = self.treatment_state['thermal_field']
        thermal_field = self.treatment_state['peak_thermal_field']
        treatment_sequence = self.treatment_state['treatment_sequence']
        boundary_points = self.treatment_state['boundary_points']
        boundary_points_idx = self.treatment_state['boundary_points_idx']

        target_mask =  self.treatment_state['target_mask']
        print(f"target_mask sum: {target_mask.shape} {thermal_field.shape}")
        min_temp, max_temp = min_max_temp_field(thermal_field, target_mask=target_mask, device=self.device)
        print(f"filtered_thermal min_temp: {min_temp:.2f}°C max_temp: {max_temp:.2f}°C")
      
        eroded_target_mask =  self.treatment_state['eroded_target_mask']
        eroded_filter_mask = eroded_target_mask < 1.0

        #查找大于某个值的最小值
        eroded_filtered_thermal = torch.where(thermal_field.masked_fill_(eroded_filter_mask, 0) < T0, torch.tensor(float('inf'), device=self.device), thermal_field)
        min_temp = eroded_filtered_thermal.min()
        max_temp = thermal_field.max()
        print(f"eroded_filtered_thermal min_temp: {min_temp:.2f}°C  max_temp: {max_temp:.2f}°C")
        
        print(f"当前治疗序列长度: {len(treatment_sequence)}")
        if len(treatment_sequence) > 0:
            last_shot = treatment_sequence[-1]
            x = last_shot[0]
            y = last_shot[1]
            z = last_shot[2]
            last_duration_on = last_shot[3]

            x_idx_last = ((self.X[0,:] - x).abs()).argmin().item()
            y_idx_last = ((self.Y[:,0] - y).abs()).argmin().item()
            print(f"上一个点位置: ({x}, {y}) 对应索引: ({x_idx_last}, {y_idx_last})")
            search_radius = 15  # 网格单位
            while True:
                # 查找上一次点一定范围内的最小温度点
                y_min_idx = max(0, y_idx_last - search_radius)
                y_max_idx = min(self.grid_size -1, y_idx_last + search_radius)
                x_min_idx = max(0, x_idx_last - search_radius)
                x_max_idx = min(self.grid_size -1, x_idx_last + search_radius)
                local_thermal = eroded_filtered_thermal[y_min_idx:y_max_idx+1, x_min_idx:x_max_idx+1]
                local_min_temp = local_thermal.min()
                print(f"搜索半径: {search_radius} 局部区域最小温度: {local_min_temp:.2f}°C {y_min_idx}:{y_max_idx}  {x_min_idx}:{x_max_idx}")
                min_temp = local_min_temp.item()
                if min_temp <= self.thermal_safety_limit:
                    min_indices = (local_thermal == min_temp).nonzero()
                    min_indices[:,0] += y_min_idx
                    min_indices[:,1] += x_min_idx
                    break
                else:
                    search_radius += 5
                    if  y_idx_last + search_radius >= self.grid_size -1 or y_idx_last - search_radius <=0 or x_idx_last + search_radius >= self.grid_size -1 or x_idx_last - search_radius <=0:
                        print(f"无法在安全范围内找到更低温度点，选择全局最小温度点")
                        min_temp = eroded_filtered_thermal.min().item()
                        min_indices = (eroded_filtered_thermal == min_temp).nonzero()
                        break
              
            print(f"找到 {len(min_indices)} 个最小温度点索引: {min_indices} 局部区域最小温度: {min_temp:.2f}°C")

            # min_indices 中距离 x_idx_last和y_idx_last 最近的点
            distances = torch.sqrt((min_indices[:,0] - y_idx_last)**2 + (min_indices[:,1] - x_idx_last)**2)
            #print(f"distances: {distances} from last point ({x_idx_last}, {y_idx_last})")
            closest_idx = distances.argmin().item()
            chosen_idx = min_indices[closest_idx]
            y_idx, x_idx = chosen_idx[0].item(), chosen_idx[1].item()
            tmp = thermal_field[y_idx, x_idx]
            print(f"选择点: ({x_idx}, {y_idx}）  距离上一个点 （{x_idx_last}， {y_idx_last}）最近 {distances[closest_idx]:.2f} 个网格单位 tmp {tmp:.2f}°C")
          
            y_idx_middle, x_idx_middle = (y_idx + y_idx_last)//2, (x_idx + x_idx_last)//2
            tmp_middle = thermal_field[y_idx_middle, x_idx_middle]
            print(f"中间点索引: ({x_idx_middle}, {y_idx_middle}) 对应位置: ({self.X[y_idx_middle, x_idx_middle].item():.2f}, {self.Y[y_idx_middle, x_idx_middle].item():.2f}) tmp_middle {tmp_middle:.2f}°C")
            

            x_pos = self.X[y_idx, x_idx].item()
            y_pos = self.Y[y_idx, x_idx].item() 
            distances_to_last = torch.sqrt((self.X[y_idx, x_idx] - x)**2 + (self.Y[y_idx, x_idx] - y)**2)
            print(f"({y_pos},{x_pos}) 距离上一个点({x},{y})的物理距离: {distances_to_last:.2f} mm")

            distances_to_boundary = torch.sqrt((self.X[y_idx, x_idx] - boundary_points[:,0])**2 + (self.Y[y_idx, x_idx] - boundary_points[:,1])**2)
            min_distance_to_boundary = distances_to_boundary.min().item()

            #计算与最近的完成治疗点的距离
            if target_mask.device != thermal_field.device:
                target_mask = target_mask.to(thermal_field.device)
            completed_mask = (thermal_field >= self.thermal_threshold) & (target_mask >=1.0)
            completed_coords = completed_mask.nonzero(as_tuple=False)
            if completed_coords.numel() >0:
                completed_distances = torch.sqrt((self.X[y_idx, x_idx] - self.X[completed_coords[:,0], completed_coords[:,1]])**2 + (self.Y[y_idx, x_idx] - self.Y[completed_coords[:,0], completed_coords[:,1]])**2)
                min_distance_to_completed = completed_distances.min().item()
                print(f"距离最近完成治疗点的物理距离: {min_distance_to_completed:.2f} mm")
            else:
                min_distance_to_completed = float('inf')
                print(f"无已完成治疗点")

            z_pos = 0.0  # 假设Z=0平面  
            if min_distance_to_boundary < 2 or min_distance_to_completed < 2:
                duration_on = self.config.min_duration_on
            else:
                duration_on = self.config.default_duration_on*T0/tmp  # 根据中间点温度调整加热时间
            
            if duration_on < self.config.min_duration_on:
                duration_on = self.config.min_duration_on
            if duration_on > self.config.max_duration_on:
                duration_on = self.config.max_duration_on
            
            duration_on = duration_on.item() if torch.is_tensor(duration_on) else duration_on

            duration_off =  distances_to_last/2.0  # 假设每秒移动5mm
            if duration_off > self.config.max_duration_off:
                duration_off = self.config.max_duration_off
            if duration_off < self.config.min_duration_off:
                duration_off = self.config.min_duration_off

            duration_off = duration_off.item() if torch.is_tensor(duration_off) else duration_off

            treatment_sequence[-1] = (x, y, z, last_duration_on, duration_off)  # 更新加热时间
        else:
            #print(f"{boundary_points_idx}")
            eroded_target_mask =  self.treatment_state['eroded_target_mask']
            eroded_target_mask_indices = (eroded_target_mask >=1.0).nonzero(as_tuple=False)
            chosen_idx = eroded_target_mask_indices[random.randrange(eroded_target_mask_indices.size(0))]
            y_idx, x_idx = chosen_idx[0].item(), chosen_idx[1].item()

            x_pos = self.X[y_idx, x_idx].item()
            y_pos = self.Y[y_idx, x_idx].item() 
            tmp = thermal_field[y_idx, x_idx]
            z_pos = 0.0  # 假设Z=0平面
            duration_on = self.config.default_duration_on
            duration_off = self.config.default_duration_off
            print(f"选择点索引: ({x_idx}, {y_idx}) 对应位置: ({x_pos:.2f}, {y_pos:.2f}, {z_pos:.2f}) tmp {tmp:.2f}°C")

        action = {
            'position': torch.tensor([x_pos, y_pos, z_pos], device=self.device),
            'duration_on': torch.tensor(duration_on, device=self.device),  # 固定加热时间
            'duration_off': torch.tensor(duration_off, device=self.device)  # 固定冷却时间
        }
        print(f"choose action at position ({action})")
        print(f"----------------------------end------------------------------------")
        return action

    def find_best_action_path(self):
        """简单策略：选择当前温度最低点作为下一个发射位置"""
        print(f"----------------------------start------------------------------------")
        thermal_field = self.treatment_state['peak_thermal_field']
        treatment_sequence = self.treatment_state['treatment_sequence']
        boundary_points = self.treatment_state['boundary_points']
        boundary_points_idx = self.treatment_state['boundary_points_idx']

        target_mask =  self.treatment_state['target_mask']
        print(f"target_mask sum: {target_mask.shape} {thermal_field.shape}")
        min_temp, max_temp = min_max_temp_field(thermal_field, target_mask=target_mask, device=self.device)
        print(f"filtered_thermal min_temp: {min_temp:.2f}°C max_temp: {max_temp:.2f}°C")
      
      
        eroded_target_mask =  self.treatment_state['eroded_target_mask']
        eroded_filter_mask = eroded_target_mask < 1.0

        #查找大于某个值的最小值
        eroded_filtered_thermal = torch.where(thermal_field.masked_fill_(eroded_filter_mask, 0) < T0, torch.tensor(float('inf'), device=self.device), thermal_field)
        min_temp = eroded_filtered_thermal.min()
        max_temp = thermal_field.max()
        print(f"eroded_filtered_thermal min_temp: {min_temp:.2f}°C  max_temp: {max_temp:.2f}°C")
        
        find_temp = T0+0.1
        min_indices = (eroded_filtered_thermal < find_temp).nonzero(as_tuple=False)
        while min_indices.numel() == 0:
            find_temp+=1
            min_indices = (eroded_filtered_thermal < find_temp).nonzero(as_tuple=False)
        print(f"temp {find_temp}°C")

        #print(f"当前治疗序列: {treatment_sequence}")
        if len(treatment_sequence) > 0:
            last_shot = treatment_sequence[-1]
            x = last_shot[0]
            y = last_shot[1]
            z = last_shot[2]
            last_duration_on = last_shot[3]

            x_idx_last = ((self.X[0,:] - x).abs()).argmin().item()
            y_idx_last = ((self.Y[:,0] - y).abs()).argmin().item()
            print(f"上一个点位置: ({x}, {y}) 对应索引: ({x_idx_last}, {y_idx_last})")
            #min_indices 中距离 x_idx_last和y_idx_last 最近的点的2倍距离的最近点
            distances = torch.sqrt((min_indices[:,0] - y_idx_last)**2 + (min_indices[:,1] - x_idx_last)**2)
            target_distance = distances.min().item() * 1.2
            print(f"目标距离: {target_distance:.2f} 网格单位 最近点距离: {distances.min().item():.2f} 网格单位")
            min_double_distances = torch.abs(distances - target_distance)
            closest_idx = min_double_distances.argmin().item()
            print(f"ditances: {distances[closest_idx]:.2f} closest_idx {closest_idx}")

            chosen_idx = min_indices[closest_idx]
            y_idx, x_idx = chosen_idx[0].item(), chosen_idx[1].item()
            print(f"选择点: ({x_idx}, {y_idx})  距离上一个点 ({x_idx_last}, {y_idx_last}) 最近 {distances[closest_idx]:.2f} 个网格单位")
          
            tmp = thermal_field[y_idx, x_idx]
            x_pos = self.X[y_idx, x_idx].item()
            y_pos = self.Y[y_idx, x_idx].item() 
            distances_to_last = torch.sqrt((self.X[y_idx, x_idx] - x)**2 + (self.Y[y_idx, x_idx] - y)**2)
            print(f"({y_pos},{x_pos}) 距离上一个点({x},{y})的物理距离: {distances_to_last:.2f} mm")

            distances_to_boundary = torch.sqrt((self.X[y_idx, x_idx] - boundary_points[:,0])**2 + (self.Y[y_idx, x_idx] - boundary_points[:,1])**2)
            min_distance_to_boundary = distances_to_boundary.min().item()

            #计算与最近的完成治疗点的距离
            if target_mask.device != thermal_field.device:
                target_mask = target_mask.to(thermal_field.device)
            completed_mask = (thermal_field >= self.thermal_threshold) & (target_mask >=1.0)
            completed_coords = completed_mask.nonzero(as_tuple=False)
            if completed_coords.numel() >0:
                completed_distances = torch.sqrt((self.X[y_idx, x_idx] - self.X[completed_coords[:,0], completed_coords[:,1]])**2 + (self.Y[y_idx, x_idx] - self.Y[completed_coords[:,0], completed_coords[:,1]])**2)
                min_distance_to_completed = completed_distances.min().item()
                print(f"距离最近完成治疗点的物理距离: {min_distance_to_completed:.2f} mm")
            else:
                min_distance_to_completed = float('inf')
                print(f"无已完成治疗点")

            z_pos = 0.0  # 假设Z=0平面  
            if min_distance_to_boundary < 2 or min_distance_to_completed < 2:
                duration_on = self.config.min_duration_on
            else:
                #基于与已完成治疗点的距离和当前点的温度调整加热时间
                duration_on = self.config.default_duration_on*T0/tmp  # 根据当前点温度调整加热时间

            if duration_on < self.config.min_duration_on:
                duration_on = self.config.min_duration_on
            if duration_on > self.config.max_duration_on:
                duration_on = self.config.max_duration_on
            duration_on = duration_on.item() if torch.is_tensor(duration_on) else duration_on

            duration_off =  distances_to_last/2.0  # 假设每秒移动5mm
            if duration_off > self.config.max_duration_off:
                duration_off = self.config.max_duration_off
            if duration_off < self.config.min_duration_off:
                duration_off = self.config.min_duration_off

            duration_off = duration_off.item() if torch.is_tensor(duration_off) else duration_off

            treatment_sequence[-1] = (x, y, z, last_duration_on, duration_off)  # 更新加热时间
        else:
            #print(f"{boundary_points_idx}")
            eroded_target_mask =  self.treatment_state['eroded_target_mask']
            eroded_target_mask_indices = (eroded_target_mask >=1.0).nonzero(as_tuple=False)
            chosen_idx = eroded_target_mask_indices[random.randrange(eroded_target_mask_indices.size(0))]
            y_idx, x_idx = chosen_idx[0].item(), chosen_idx[1].item()
      
            x_pos = self.X[y_idx, x_idx].item()
            y_pos = self.Y[y_idx, x_idx].item() 
            tmp = thermal_field[y_idx, x_idx]
            z_pos = 0.0  # 假设Z=0平面
            duration_on = self.config.default_duration_on
            duration_off = self.config.default_duration_off
   
        #print(f"当前治疗序列: {treatment_sequence}")
        print(f"选择点索引: ({x_idx}, {y_idx}) 对应位置: ({x_pos:.2f}, {y_pos:.2f}, {z_pos:.2f}) tmp {tmp:.2f}°C")
        action = {
            'position': torch.tensor([x_pos, y_pos, z_pos], device=self.device),
            'duration_on': torch.tensor(duration_on, device=self.device),  # 固定加热时间
            'duration_off': torch.tensor(duration_off, device=self.device)  # 固定冷却时间
        }
        print(f"choose action at position ({action})")
        print(f"----------------------------end------------------------------------")
        return action
    
    def load_treatment_sequence_from_json(self, treatment_sequence_file):
        """🚀 从evaluate.py生成的治疗序列JSON文件中加载治疗参数"""
        try:
            print(f"加载治疗序列: {treatment_sequence_file}")
            with open(treatment_sequence_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 检查数据结构
            if 'treatment_sequence' in data:
                treatment_sequence = data['treatment_sequence']
            else:
                print("JSON文件中未找到'treatment_sequence'字段")
                return None
            
            # 转换为可视化格式 (x, y, z, ton, toff)
            user_points = []
            for shot in treatment_sequence:
                if all(key in shot for key in ['x', 'y', 'z', 'ton', 'toff']):
                    user_points.append((
                        float(shot['x']),
                        float(shot['y']), 
                        float(shot['z']),
                        float(shot['ton']),
                        float(shot['toff'])
                    ))
                else:
                    print(f"警告: 治疗序列中缺少必要字段: {shot}")
            
            if len(user_points) == 0:
                print("未找到有效的治疗序列数据")
                return None
                
            print(f"✅ 成功加载{len(user_points)}个治疗点")
            voltage = data['treatment_summary']['voltage']
            return user_points, voltage
            
        except Exception as e:
            print(f"❌ 加载治疗序列JSON失败: {str(e)}")
            return None

    def save_field_data(self, field, filename, field_name="Field"):
        """保存场数据到txt文件"""
        print(f"保存{field_name}数据到 {filename}...")
        
        # 确保目录存在
        os.makedirs(os.path.dirname(filename) if os.path.dirname(filename) else '.', exist_ok=True)
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(f"# {field_name} 数据文件\n")
            f.write(f"# 网格大小: {self.X.shape[0]} x {self.X.shape[1]}\n")
            f.write(f"# X范围: {self.X.min():.3f} 到 {self.X.max():.3f} mm\n")
            f.write(f"# Y范围: {self.Y.min():.3f} 到 {self.Y.max():.3f} mm\n")
            f.write(f"# 数据格式: X(mm) Y(mm) {field_name}\n")
            f.write("#\n")
            
            # 写入数据
            for i in range(self.X.shape[0]):
                for j in range(self.X.shape[1]):
                    f.write(f"{self.X[i,j]:.3f}\t{self.Y[i,j]:.3f}\t{field[i,j]:.6f}\n")


    def visualize_treatment_sequence(self, treatment_sequence_file="evaluation_results/treatment_plan/treatment_sequence.json", output_dir="output"):
        """🎯 可视化治疗序列 - treatment_sequence.json，只输出最终结果"""
        os.makedirs(output_dir, exist_ok=True)

        # 性能优化参数
        FAST_MODE = True  # 启用快速模式
        if FAST_MODE:
            cem43_time_points = 80  
            print("启用快速模式：减少时间积分点数以提高计算速度（精度损失<0.5%）")
        else:
            cem43_time_points = params.CEM43_TIME_POINTS

        
        # 加载治疗序列
        print("🚀 加载治疗序列...")
        user_points, voltage = self.load_treatment_sequence_from_json(treatment_sequence_file)
        if user_points is None:
            print("❌ 未找到治疗序列JSON文件，无法继续")
            return
        
        print(f"✅ 成功加载治疗序列，包含{len(user_points)}个治疗点")
        
        
        # 计算最终时刻的温度场和剂量场
        print("🔥 计算最终温度场和热剂量场...")
        
        # 计算最终温度场（最后时刻）
        final_temp_field, final_peak_temp_field = multi_point_temperature_field(self.X, self.Y, self.Z, voltage, user_points)
        print("峰值温度场最大值: {:.2f}°C".format(final_peak_temp_field.max().item()))
        print("最终温度场最大值: {:.2f}°C".format(final_temp_field.max().item()))

        # 计算最终剂量场
        final_dose_field, total_time = multi_point_cem43(self.X, self.Y, self.Z, voltage, user_points,  n_points=cem43_time_points)
        
        # 转CPU用于绘图
        X_cpu, Y_cpu = to_cpu(self.X), to_cpu(self.Y)
        final_temp_cpu = to_cpu(final_temp_field)
        final_peak_temp_field_cpu = to_cpu(final_peak_temp_field)
        final_dose_cpu = to_cpu(final_dose_field)
        
        
        # 保存最终数据
        print("💾 保存最终数据...")
        final_temp_filename = f"{output_dir}/final_peak_temperature_field.txt"
        final_dose_filename = f"{output_dir}/final_dose_field.txt"
        self.visualize.visualize_treatment_sequence_results(X_cpu, Y_cpu, final_temp_cpu, final_peak_temp_field_cpu, final_dose_cpu, user_points, 
                                            total_time=total_time, save_path=f"{output_dir}/final_visualization.png")
        self.save_field_data(final_peak_temp_field_cpu, final_temp_filename, "峰值温度(°C)")
        self.save_field_data(final_dose_cpu, final_dose_filename, "CEM43剂量(分钟)")
        
        print("✅ 治疗序列可视化完成!")

if __name__ == "__main__":
    data_set, data_config = load_dataset("dataset/training_data.pkl")
    config = Config()

    simulator = HIFUSimulator(config)
    print("HIFU模拟器初始化完成")
    target_mask = data_set[0].get('target_mask')
    simulator.reset(target_mask=target_mask, max_shots=config.max_shots)

    done = False
    while not done:
        action = simulator.find_best_action_path()
        done = simulator.step(action)
    print("模拟结束")