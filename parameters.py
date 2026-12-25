"""
HIFU参数管理模块
包含:
- 加热/冷却时间参数组合
- 焦点坐标选择
- 可视化网格参数
- 物理常数
- 从evaluate.py生成的治疗序列JSON中读取参数
"""

import json
import os
import math
from typing import List, Tuple, Optional

# ------------------------- 治疗参数配置组 -------------------------
# 每组格式: (ton, toff, 描述)
TREATMENT_PRESETS = [
    (0.5, 1.5, "长时间冷却")
]

# 默认使用的参数组索引
DEFAULT_PRESET_INDEX = 0  # 修正为0，因为现在只有一个预设


# 是否生成等值线
SHOW_CONTOURS = True

# 图形参数
FIGURE_SIZE = (12, 5)  # 主图形尺寸
FIGURE_DPI = 150       # 图形DPI
CURVE_FIGURE_SIZE = (6, 6)  # 温度曲线图尺寸

# 物理常数
T0 = 37.0              # 体温°C
SIGMA_XY = 1.052        # 横向焦域 (优化后使Ton=1秒时温度>56度区域直径为1.3mm)
SIGMA_Z = 8.0/2.35/2          # 纵向焦域 (保持纵横比4:1)

K_COOL = 0.42          # 冷却指数系数（减慢冷却速度）
K_R = 0.3023            # 加热系数（调整以匹配实际温度需求）
DELTA_T_MAX = 86.74     # 最大温升（确保在ton=2.5s时能达到83°C目标温度）
HEATING_PARAMS = {}

import math

def calc_num_gaussian_points(X_d, sigma=None):
    """
    根据论文公式自动计算高斯焦点数量N
    N = floor(X_d / sigma + 0.5) + 1
    参数:
        X_d: 目标区域半宽 (mm)
        sigma: 高斯空间标准差 (mm)，默认取SIGMA_XY
    返回:
        N: 需要的高斯焦点数量
    """
    if sigma is None:
        sigma = SIGMA_XY
    return math.floor(X_d / sigma + 0.5) + 1

# ------------------------- 便捷函数 -------------------------
def get_treatment_params(index=None):
    """获取特定索引的治疗参数组"""
    if index is None:
        index = DEFAULT_PRESET_INDEX
    
    # 确保索引有效
    index = max(0, min(index, len(TREATMENT_PRESETS)-1))
    return TREATMENT_PRESETS[index]

def reload_heating_params():
    global HEATING_PARAMS
    # 温度计算模型参数
    json_path = os.path.join("docs", "heating_params.json")
    if os.path.exists(json_path):
        with open(json_path, 'r') as f:
            HEATING_PARAMS = json.load(f)

def get_heating_params(voltage: str) -> dict:
    """获取特定电压下的加热参数"""
    return HEATING_PARAMS.get(voltage, {})

reload_heating_params()