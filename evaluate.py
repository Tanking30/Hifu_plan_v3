import os

from parameters import T0
# 修复OMP库重复初始化错误
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import json
import cv2
import numpy as np
import torch
import math
from config import Config
from network import LSTMPolicyNetwork
from simulator import HIFUSimulator
from datetime import datetime
from visualize import Visualize
from utils import create_uniform_grid
import torch.nn as nn

class HIHUPlanEvaluator:
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        config = Config()
        self.simulator = HIFUSimulator(config)
        print("HIFU模拟器初始化完成")
        self.grid_size = self.simulator.grid_size
        self.simulation_domain_size = config.simulation_domain_size
        self.max_shots = config.max_shots

        self.per_action_dim = int(getattr(self.config, "per_action_dim", 5))
        self.num_actions = int(getattr(self.config, "max_shots", 20))
    

        # 关键：位置输出可学习尺度（比 clamp 更容易学到正确 mm 尺度）
        domain_half = float(getattr(self.config, "simulation_domain_size", 1.0)) / 2.0
        self.pos_scale = nn.Parameter(torch.tensor(domain_half, device=self.config.device, dtype=torch.float32))
    
    def _normalize_coordinates(self, points, grid_size):
        """🚀 修复：将JSON坐标转换到训练坐标系统 [-40.0, 40.0] mm"""
        
        # 1. JSON坐标已经是物理坐标（mm），不需要转换
        physical_points = points.copy()  # 直接使用，不乘以0.1
        
        # 2. 计算肿瘤在物理坐标系中的中心
        tumor_center_x = np.mean(physical_points[:, 0])
        tumor_center_y = np.mean(physical_points[:, 1])
        
        
        # 如果肿瘤中心已经在 (0, 0)，则不需要移动
        if abs(tumor_center_x) < 1e-6 and abs(tumor_center_y) < 1e-6:
            centered_points = physical_points.copy()
        else:
            # 3. 将肿瘤中心移动到训练坐标系统的中心 (0, 0)
            centered_points = physical_points.copy()
            centered_points[:, 0] = physical_points[:, 0] - tumor_center_x
            centered_points[:, 1] = physical_points[:, 1] - tumor_center_y
        
        
        # 检查肿瘤是否在训练范围内
        max_x = np.abs(centered_points[:, 0]).max()
        max_y = np.abs(centered_points[:, 1]).max()
        # 向下取整到最近的整数
        training_range =  math.floor(self.simulation_domain_size/2)  # 训练坐标系统范围 [-50, 50] mm
        
        scale_factor = 1.0
        if max_x > training_range or max_y > training_range:
            scale_factor = min(training_range / max_x, training_range / max_y) * 0.9  # 留10%边距
            centered_points = centered_points * scale_factor
        print(f"肿瘤最大坐标: x={max_x:.2f} mm, y={max_y:.2f} mm")
        print(f"训练坐标系统范围: ±{training_range} mm")
        print(f"肿瘤中心位置: ({tumor_center_x:.2f}, {tumor_center_y:.2f}) mm")
        print(f"肿瘤坐标归一化后最大值: x={centered_points[:,0].max():.2f} mm, y={centered_points[:,1].max():.2f} mm")
        print(f"肿瘤坐标归一化后最小值: x={centered_points[:,0].min():.2f} mm, y={centered_points[:,1].min():.2f} mm")
        print(f"肿瘤中心移动到 (0,0)，缩放因子: {scale_factor:.3f}")
            
        # 4. 将坐标归一化到网格尺寸 (0 到 grid_size-1)
        # 训练坐标系统范围，对应网格 [0, grid_size-1]
        grid_coords = centered_points.copy()
        grid_coords[:, 0] = (centered_points[:, 0] + training_range) * (grid_size - 1) / (2 * training_range)
        grid_coords[:, 1] = (centered_points[:, 1] + training_range) * (grid_size - 1) / (2 * training_range)
        
        # 确保坐标在有效范围内
        grid_coords[:, 0] = np.clip(grid_coords[:, 0], 0, grid_size - 1)
        grid_coords[:, 1] = np.clip(grid_coords[:, 1], 0, grid_size - 1)
        
        
        # 保存坐标转换信息用于后续转换
        self.coord_range = {
            'tumor_center': (tumor_center_x, tumor_center_y),
            'training_range': training_range,
            'grid_size': grid_size,
            'scale_factor': scale_factor
        }
        
        return grid_coords
    
    def hifu_input_points_to_physical(self, hifu_points):
        """🚀 将HIFU输入坐标从网格坐标转换回真实物理坐标(mm)"""   
        pyhsical_points = hifu_points.copy()
        pyhsical_points[:,0] = hifu_points[:,0] - self.config.hifu_input_center_x 
        pyhsical_points[:,1] = self.config.hifu_input_center_y - hifu_points[:,1]

        # 2. 缩放回物理坐标系
        scale_factor_x = self.config.simulation_domain_size/(self.config.hifu_input_width*2)
        scale_factor_y = self.config.simulation_domain_size/(self.config.hifu_input_height*2)
        pyhsical_points[:,0] = pyhsical_points[:,0] * scale_factor_x/1.0112359
        pyhsical_points[:,1] = pyhsical_points[:,1] * scale_factor_y/1.0169492
       
        return pyhsical_points

    def physical_to_hifu_input_points(self, physical_points):
        """🚀 将物理坐标(mm)转换为HIFU输入坐标"""   
        hifu_points = physical_points.copy()
        
        # 1. 缩放到训练坐标系
        scale_factor_x = (self.config.hifu_input_width*2)/self.config.simulation_domain_size
        scale_factor_y = (self.config.hifu_input_height*2)/self.config.simulation_domain_size
        hifu_points[:,0] = physical_points[:,0] * scale_factor_x * 1.0112359
        hifu_points[:,1] = physical_points[:,1] * scale_factor_y * 1.0169492
        
        # 2. 移动到HIFU输入中心位置
        hifu_points[:,0] = hifu_points[:,0] + self.config.hifu_input_center_x 
        hifu_points[:,1] = self.config.hifu_input_center_y - hifu_points[:,1]
        
        return hifu_points
    
    def physical_to_grid_points(self, physical_points):
                # 向下取整到最近的整数
        training_range =  math.floor(self.simulation_domain_size/2)  # 训练坐标系统范围 [-50, 50] mm
        grid_coords = physical_points.copy()
        grid_coords[:, 0] = (physical_points[:, 0] + training_range) * (self.grid_size - 1) / (2 * training_range)
        grid_coords[:, 1] = (physical_points[:, 1] + training_range) * (self.grid_size - 1) / (2 * training_range)
        
        # 确保坐标在有效范围内
        grid_coords[:, 0] = np.clip(grid_coords[:, 0], 0, self.grid_size - 1)
        grid_coords[:, 1] = np.clip(grid_coords[:, 1], 0, self.grid_size - 1)
        
        return grid_coords
    
    def grid_to_physical_points(self, grid_points):
        # 向下取整到最近的整数
        training_range =  math.floor(self.simulation_domain_size/2)  # 训练坐标系统范围 [-50, 50] mm
        physical_coords = grid_points.copy()
        physical_coords[:, 0] = grid_points[:, 0] * (2 * training_range) / (self.grid_size - 1) - training_range
        physical_coords[:, 1] = grid_points[:, 1] * (2 * training_range) / (self.grid_size - 1) - training_range
        
        return physical_coords
    
    def hifu_input_height_width_to_physical(self, hifu_height, hifu_width):
        """🚀 将HIFU输入高度和宽度转换为物理尺寸(mm)"""   
        physical_height = hifu_height * (self.config.simulation_domain_size/(self.config.hifu_input_height*2))
        physical_width = hifu_width * (self.config.simulation_domain_size/(self.config.hifu_input_width*2))
        return physical_height, physical_width

    def pyhsical_to_hifu_input_height_width(self, physical_height, physical_width):
        """🚀 将物理尺寸(mm)转换为HIFU输入高度和宽度"""   
        hifu_height = physical_height * (self.config.hifu_input_height*2/self.config.simulation_domain_size)
        hifu_width = physical_width * (self.config.hifu_input_width*2/self.config.simulation_domain_size)
        return hifu_height, hifu_width
    
    def physical_to_grid_height_width(self, physical_height, physical_width):
        """🚀 将物理尺寸(mm)转换为网格"""
        training_range =  math.floor(self.simulation_domain_size/2)  # 训练坐标系统范围 [-50, 50] mm
        grid_height = physical_height * (self.grid_size - 1) / (2 * training_range)
        grid_width = physical_width * (self.grid_size - 1) / (2 * training_range)
        return grid_height, grid_width
    

    def grid_to_physical_height_width(self, grid_height, grid_width):
        """🚀 将网格尺寸转换为物理尺寸(mm)"""
        training_range =  math.floor(self.simulation_domain_size/2)  # 训练坐标系统范围 [-50, 50] mm
        physical_height = grid_height * (2 * training_range) / (self.grid_size - 1)
        physical_width = grid_width * (2 * training_range) / (self.grid_size - 1)
        return physical_height, physical_width

    def load_instance_from_json(self, json_file_path):
        """🚀 从AIPlanSave.json文件加载肿瘤图形数据"""
        print(f"正在加载肿瘤图形数据: {json_file_path}")
        
        try:
            with open(json_file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if 'regions' not in data:
                raise ValueError("JSON文件中未找到'regions'字段")
            
            # 创建图像网格
            grid_size = self.grid_size
  
            
            # 处理每个肿瘤区域
            tumor_mask = np.zeros((grid_size, grid_size), dtype=np.uint8)
            tumor_regions = []
            sensitive_areas = []
            for region in data['regions']:
                if 'points' in region and len(region['points']) > 2:
                    # 提取坐标点
                    points = np.array([[p['x'], p['y']] for p in region['points']], dtype=np.float32)
                    pyhisical_points = self.hifu_input_points_to_physical(points)
                    print(f"多边形区域原始HIFU输入坐标点: {points}")
                    print(f"多边形区域物理坐标点: {pyhisical_points}")
                    
                    # 坐标归一化到网格尺寸
                    grid_points = self.physical_to_grid_points(pyhisical_points)
                    print(f"多边形区域归一化网格坐标点: {grid_points}")
                    
                    # 创建多边形并填充
                    points_int = grid_points.astype(np.int32)

                    if 'sensitive_area' in region and region['sensitive_area']:
                        cv2.fillPoly(tumor_mask, [points_int], 0)  # 敏感区域用灰色表示
                        sensitive_areas.append({
                            'depth': region.get('depth', 10),
                            'original_points': points,
                            'physical_points': pyhisical_points,
                            'normalized_points': grid_points,
                            'area': cv2.contourArea(points_int)
                        })
                    else:
                        cv2.fillPoly(tumor_mask, [points_int], 255)
                        # 保存区域信息
                        tumor_regions.append({
                            'depth': region.get('depth', 10),
                            'original_points': points,
                            'physical_points': pyhisical_points,
                            'normalized_points': grid_points,
                            'area': cv2.contourArea(points_int)
                        })
                elif 'type' in region and region['type'] == 'rect':
                    # 处理矩形形区域
                    x = region.get('x', self.config.hifu_input_center_x)
                    y = region.get('y', self.config.hifu_input_center_y)
                    h = region.get('h', self.config.hifu_input_height/2)
                    w = region.get('w', self.config.hifu_input_width/2)
                    rect_points = np.array([[x, y],
                                           [x+w, y],
                                           [x+w, y+h],
                                           [x, y+h]], dtype=np.float32)
                    physical_rect_points = self.hifu_input_points_to_physical(rect_points)
                    grid_points = self.physical_to_grid_points(physical_rect_points)
                    print(f"多边形区域原始HIFU输入坐标点: {rect_points}")
                    print(f"多边形区域物理坐标点: {physical_rect_points}")
                    print(f"多边形区域归一化网格坐标点: {grid_points}")
                    # 坐标归一化到网格尺寸
                    rect_points_int = grid_points.astype(np.int32)
                    print(f"矩形区域网格坐标点整数: {rect_points_int}")
                    if 'sensitive_area' in region and region['sensitive_area']:
                        cv2.fillPoly(tumor_mask, [rect_points_int], 0)  # 敏感区域用灰色表示
                        sensitive_areas.append({
                            'depth': region.get('depth', 10),
                            'original_points': rect_points,
                            'physical_points': physical_rect_points,
                            'normalized_points': grid_points,
                            'area': cv2.contourArea(rect_points_int)
                        })
                    else:
                        cv2.fillPoly(tumor_mask, [rect_points_int], 255)
                        # 保存区域信息
                        tumor_regions.append({
                            'depth': region.get('depth', 10),
                            'original_points': rect_points,
                            'physical_points': physical_rect_points,
                            'normalized_points': grid_points,
                            'area': cv2.contourArea(rect_points_int)
                        })
 
                elif 'type' in region and region['type'] == 'ellipse':
                    # 处理椭圆区域
                    x = region.get('cx', self.config.hifu_input_center_x)
                    y = region.get('cy', self.config.hifu_input_center_y)
                    h = region.get('ry', self.config.hifu_input_height)
                    w = region.get('rx', self.config.hifu_input_width)
                    center_point = np.array([[x, y]], dtype=np.float32)

                    physical_center = self.hifu_input_points_to_physical(center_point)[0]
                    grid_center = self.physical_to_grid_points(np.array([physical_center]))[0]  

                    print(f"椭圆区域中心点: HIFU输入坐标 {center_point[0]}, h {h}, w {w}")
                    physical_height, physical_width = self.hifu_input_height_width_to_physical(h, w)
                    grid_height, grid_width = self.physical_to_grid_height_width(physical_height, physical_width)


                    axes = (int(grid_width), int(grid_height))
                    print(f"椭圆区域: 中心 {center_point[0]}, 物理中心 {physical_center}, 网格中心 {grid_center}, 物理尺寸 ({physical_height:.2f}mm, {physical_width:.2f}mm), 网格尺寸 {axes}")
                    if 'sensitive_area' in region and region['sensitive_area']:
                        cv2.ellipse(tumor_mask,
                                    (int(grid_center[0]), int(grid_center[1])),
                                    axes,
                                    0, 0, 360,
                                    0, -1)
                        sensitive_areas.append({ 
                            'depth': region.get('depth', 10),
                            'original_center': center_point,
                            'physical_center': physical_center,
                            'normalized_points': grid_center,
                            'area': np.pi * axes[0] * axes[1]
                        })
                    else:
                        cv2.ellipse(tumor_mask,
                                    (int(grid_center[0]), int(grid_center[1])),
                                    axes,
                                    0, 0, 360,
                                    255, -1)
                        # 保存区域信息
                        tumor_regions.append({ 
                            'depth': region.get('depth', 10),
                            'original_center': center_point,
                            'physical_center': physical_center,
                            'normalized_points': grid_center,
                            'area': np.pi * axes[0] * axes[1]
                        })
                else:
                    print("⚠️ 未知区域类型，跳过该区域")
                    continue
   
            
            # 转换为tensor格式
            tumor_mask_tensor = torch.from_numpy(tumor_mask / 255.0).float()
            
            # 创建实例数据 - 使用配置中的最大治疗点数量
            instance = {
                'depth': tumor_regions[0]['depth'] if tumor_regions else 10,
                'target_mask': tumor_mask_tensor.to(self.device),
                'thermal_field': torch.full_like(tumor_mask_tensor, T0).to(self.device),
                'max_shots': self.max_shots,
                'tumor_regions': tumor_regions,
                'sensitive_areas': sensitive_areas,
                'source_file': json_file_path
            }
            
            print(f"✅ 成功加载肿瘤图形数据:")
            print(f"   - 肿瘤区域数量: {len(tumor_regions)}")
            print(f"   - 总肿瘤面积: {np.sum(tumor_mask) / 255:.0f} 像素")
            print(f"   - 网格尺寸: {grid_size}x{grid_size}")
            
            return instance
            
        except Exception as e:
            print(f"❌ 加载肿瘤图形数据失败: {str(e)}")
            raise

    def load_checkpoint(self, checkpoint_path):
        """加载模型检查点"""
        print(f"正在加载模型检查点: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        model = LSTMPolicyNetwork(self.config).to(self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        print("✅ 模型检查点加载完成")
        self.network = model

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

    def create_treatment_sequence(self, instance_file_name = 'AIPlanSave.json'):
        instance = self.load_instance_from_json(instance_file_name)
        depth = instance.get('depth', 0)
        target_mask = instance.get('target_mask')
        thermal_field = instance.get('thermal_field')
   
        self.simulator.reset(depth=depth, target_mask=target_mask, max_shots=self.max_shots)
        self.load_checkpoint('models/model_epoch_300.pth')
        with torch.no_grad():
            done = False
            while not done:
                #action = self.simulator.find_best_action_path_bk()
                policy_logits, _ = self.network(thermal_fields=[thermal_field], target_masks=[target_mask])
                policies = self.extract_policy(policy_logits)
                for act in policies:
                    print(f"执行治疗点: 位置(mm) {act['position'].cpu().numpy()}, 开启时间(s) {act['duration_on'].item():.2f}, 关闭时间(s) {act['duration_off'].item():.2f}, 存在概率 {act['prob_exist'].item():.3f}")
                    if act['duration_on'].item() == 0  and act['duration_off'].item() == 0 and act['position'].sum().item() == 0:
                        done = True
                        break

                    if act['prob_exist'].item() < 0.5:
                        print("跳过该治疗点（存在概率低）")
                        done = True
                        break

                    done = self.simulator.step(act)
                    if done:
                        break
                
            print("模拟结束")
        results_dir = f"evaluation_results"
        self.simulator.save_treatment_plan_result(results_dir, instance_file_name)

    def create_treatment_sequence_from_dataset(self, dataset_path='dataset/training_data.pkl', sample_idx=0, model_path='models/model_epoch_300.pth'):
        """🚀 从dataset中取一个样本创建治疗序列"""
        import pickle
        print(f"正在从数据集加载样本: {dataset_path}, 索引: {sample_idx}")
        
        if not os.path.exists(dataset_path):
            print(f"数据集文件不存在: {dataset_path}")
            return

        with open(dataset_path, 'rb') as f:
            save_data = pickle.load(f)
        dataset = save_data['dataset']
        data_config = save_data.get('config', {})

        
        if sample_idx < 0 or sample_idx >= len(dataset):
            print(f"样本索引 {sample_idx} 超出范围 (总数: {len(dataset)})")
            return

        instance = dataset[sample_idx]
        
        # 提取数据
        target_mask = instance['target_mask']
        if not torch.is_tensor(target_mask):
            target_mask = torch.tensor(target_mask, dtype=torch.float32)
        target_mask = target_mask.to(self.device)

        # 确保 thermal_field 存在
        if 'thermal_field' in instance:
            thermal_field = instance['thermal_field']
            if not torch.is_tensor(thermal_field):
                thermal_field = torch.tensor(thermal_field, dtype=torch.float32)
            thermal_field = thermal_field.to(self.device)
        else:
            thermal_field = torch.full_like(target_mask, T0).to(self.device)

        depth = instance.get('depth', 0) # 默认深度
        
        print(f"样本加载成功 - 深度: {depth}mm")

        self.simulator.reset(depth=depth, target_mask=target_mask, max_shots=self.max_shots)
        self.load_checkpoint(model_path)

        with torch.no_grad():
            done = False
            while not done:
                policy_logits, _ = self.network(thermal_fields=[thermal_field], target_masks=[target_mask])
                policies = self.extract_policy(policy_logits)
                for act in policies:
                    print(f"执行治疗点: 位置(mm) {act['position'].cpu().numpy()}, 开启时间(s) {act['duration_on'].item():.2f}, 关闭时间(s) {act['duration_off'].item():.2f}, 存在概率 {act['prob_exist'].item():.3f}")
                    
                    if act['prob_exist'].item() < 0.5:
                        print("跳过该治疗点（存在概率低）")
                        done = True
                        break

                    done = self.simulator.step(act)
                    if done:
                        break
                
                # 只有一次推理，防止死循环
                if not done: 
                     print("序列执行完毕，但模拟器未标记完成（可能未达max_shots），强制结束")
                     done = True

            print("模拟结束")
        
        results_dir = f"evaluation_results"
        file_name = f"dataset_sample_{sample_idx}"
        self.simulator.save_treatment_plan_result(results_dir, file_name)

if __name__ == "__main__":
    config = Config()
    hifu_plan_evaluator = HIHUPlanEvaluator(config)
    # hifu_plan_evaluator.create_treatment_sequence()
    # 示例: 从dataset读取第0个样本进行评估
    hifu_plan_evaluator.create_treatment_sequence_from_dataset(sample_idx=0)
