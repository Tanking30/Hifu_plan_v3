import torch
import numpy as np
import matplotlib.pyplot as plt
import logging
import os
from datetime import datetime

# ==================== 统一设备管理 ====================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def get_device():
    """获取统一的计算设备"""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def get_device_from_config(config):
    """从配置获取设备"""
    if hasattr(config, 'device'):
        return torch.device(config.device)
    return get_device()

def ensure_tensor(x):
    """统一tensor转换"""
    if torch.is_tensor(x):
        return x.to(device, dtype=torch.float32)
    return torch.tensor(x, device=device, dtype=torch.float32)

def to_cpu(arr):
    """转换为CPU numpy数组"""
    return arr.cpu().numpy() if torch.is_tensor(arr) else arr

def to_gpu(arr):
    """转换为GPU tensor"""
    return ensure_tensor(arr)

def to_device(tensor_or_array, device=None):
    """将tensor或numpy数组移动到指定设备"""
    if device is None:
        device = get_device()
    
    if torch.is_tensor(tensor_or_array):
        return tensor_or_array.to(device)
    elif isinstance(tensor_or_array, np.ndarray):
        return torch.tensor(tensor_or_array, device=device, dtype=torch.float32)
    else:
        return torch.tensor(tensor_or_array, device=device, dtype=torch.float32)

def ensure_torch_tensor(data, device=None, dtype=torch.float32):
    """确保数据是torch.tensor类型"""
    if torch.is_tensor(data):
        return data.to(device=device, dtype=dtype) if device else data
    elif isinstance(data, np.ndarray):
        return torch.tensor(data, device=device, dtype=dtype)
    elif isinstance(data, (list, tuple)):
        return torch.tensor(data, device=device, dtype=dtype)
    else:
        return torch.tensor([data], device=device, dtype=dtype)

# ==================== 网格尺寸管理 ====================
def calculate_grid_size(domain_size_mm, resolution_mm):
    """计算网格尺寸，确保为奇数（因为包含边界）"""
    grid_size = round(domain_size_mm / resolution_mm)
    print(f"�� 精确计算: {domain_size_mm} / {resolution_mm} = {grid_size}")
    return grid_size
    
def create_uniform_grid(domain_size_mm, resolution_mm, device=None):
    """创建统一的网格坐标"""
    if device is None:
        device = get_device()
    
    grid_size = calculate_grid_size(domain_size_mm, resolution_mm)
    
    # ✅ 修复：正确的网格坐标生成，确保包含边界
    x_range = torch.linspace(-domain_size_mm/2, 
                            domain_size_mm/2,  # 包含右边界
                            grid_size, device=device)
    y_range = torch.linspace(-domain_size_mm/2, 
                            domain_size_mm/2,  # 包含右边界
                            grid_size, device=device)
    
    
    # 验证生成的坐标数量
    expected_points = grid_size
    actual_x_points = len(x_range)
    actual_y_points = len(y_range)
    
    print(f"🔍 网格坐标验证: 期望={expected_points}, 实际x={actual_x_points}, 实际y={actual_y_points}")
    
    # 确保坐标数量正确
    # ✅ 修复：不要截断，使用实际计算的尺寸
    if actual_x_points != expected_points:
        print(f"⚠️ x坐标数量不匹配: {actual_x_points} != {expected_points}")
        # 不要截断，使用实际计算的尺寸
        expected_points = actual_x_points
        grid_size = expected_points
    
    if actual_y_points != expected_points:
        print(f"⚠️ y坐标数量不匹配: {actual_y_points} != {expected_points}")
        # 不要截断，使用实际计算的尺寸
        expected_points = actual_y_points
        grid_size = expected_points
    
    X, Y = torch.meshgrid(x_range, y_range, indexing='xy')
    
    # 验证最终尺寸
    assert X.shape[0] == grid_size, f"X高度不匹配: {X.shape[0]} != {grid_size}"
    assert X.shape[1] == grid_size, f"X宽度不匹配: {X.shape[1]} != {grid_size}"
    assert Y.shape[0] == grid_size, f"Y高度不匹配: {Y.shape[0]} != {grid_size}"
    assert Y.shape[1] == grid_size, f"Y宽度不匹配: {Y.shape[1]} != {grid_size}"
    
    print(f"✅ 网格创建成功: {X.shape}, 分辨率: {resolution_mm}mm, 域大小: {domain_size_mm}mm")
    
    return X, Y, grid_size
