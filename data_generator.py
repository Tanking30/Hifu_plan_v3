import os

from parameters import T0
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import pickle
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.interpolate import splprep, splev
import cv2

from visualize import Visualize

class TumorDataGenerator:
    """精简版肿瘤数据生成器 - 集中主要功能，确保边界点和mask匹配"""
    
    def __init__(self, config):
        """初始化数据生成器"""
        self.config = config
        from utils import get_device_from_config
        self.device = get_device_from_config(config)
        
        # 网格设置 - 修复网格范围问题
        self.grid_size_mm = config.simulation_domain_size  # ✅ 直接使用配置值
        self.grid_resolution = config.grid_resolution
        self.grid_size = config.grid_size  # ✅ 直接使用配置计算的网格尺寸
    
        # 创建网格坐标 - 使用utils.py的统一方法
        from utils import create_uniform_grid
        self.X, self.Y, calculated_grid_size = create_uniform_grid(
            self.grid_size_mm, self.grid_resolution, self.device
        )
    
    # ✅ 修复：添加缺失的坐标数组
        self.x_range = self.X[0, :]  # 第一行的x坐标
        self.y_range = self.Y[:, 0]  # 第一列的y坐标
        self.x_min, self.x_max = self.X.min().cpu().numpy(), self.X.max().cpu().numpy()
        self.y_min, self.y_max = self.Y.min().cpu().numpy(), self.Y.max().cpu().numpy()
    
    
    # 验证网格尺寸一致性
        if calculated_grid_size != self.grid_size:
            print(f"⚠️ 网格尺寸不一致: config={self.grid_size}, calculated={calculated_grid_size}")
            self.grid_size = calculated_grid_size
    
        self.H, self.W = self.X.shape
        
        # 肿瘤参数
        self.min_area_cm2, self.max_area_cm2 = 2.0, 9.0
        self.min_vertices, self.max_vertices = 10, 60  # 大幅增加顶点数量，确保充分体现肿瘤形状特征
        
        print(f"Generator: {self.H}x{self.W} grid, {self.grid_resolution}mm resolution, {self.grid_size_mm}x{self.grid_size_mm}mm domain")
    
    def generate_random_tumor_shape(self, center_x=0, center_y=0, target_area_cm2=None):
        """生成随机肿瘤形状"""
        if target_area_cm2 is None:
            target_area_cm2 = np.random.uniform(self.min_area_cm2, self.max_area_cm2)
        
        # 生成顶点
        num_vertices = np.random.randint(self.min_vertices, self.max_vertices + 1)
        base_radius = np.sqrt(target_area_cm2 * 100 / np.pi)
        
        # 确保肿瘤半径不超过网格范围的一半
        max_radius = min(base_radius, self.grid_size_mm / 4)  # 留出边距
        base_radius = max_radius
        
        # 生成角度和半径 - 使用更平滑的变化
        angles = np.sort(np.random.uniform(0, 2*np.pi, num_vertices))
        
        # 使用更平滑的半径变化，避免尖锐形状
        # 生成基础半径序列，然后添加小的随机变化
        base_radii = np.ones(num_vertices) * base_radius
        
        # 添加低频变化（模拟肿瘤的整体形状变化）
        low_freq_noise = np.random.normal(0, 0.1, num_vertices)  # 减小噪声幅度
        # 使用移动平均进一步平滑
        window_size = max(3, num_vertices // 8)
        low_freq_noise = np.convolve(low_freq_noise, np.ones(window_size)/window_size, mode='same')
        
        # 添加高频变化（模拟表面细节）
        high_freq_noise = np.random.normal(0, 0.05, num_vertices)  # 更小的噪声
        
        radii = base_radii + low_freq_noise + high_freq_noise
        
        # 确保半径在合理范围内
        radii = np.clip(radii, base_radius * 0.7, base_radius * 1.3)
        
        # 生成顶点
        vertices = np.column_stack([
            center_x + radii * np.cos(angles),
            center_y + radii * np.sin(angles)
        ])
        
        # 添加很小的噪声和平滑
        vertices += np.random.normal(0, 0.1, vertices.shape)  # 减小噪声
        vertices = self._smooth_shape(vertices)
        
        # 确保闭合
        if not np.allclose(vertices[0], vertices[-1]):
            vertices = np.vstack([vertices, vertices[0]])
        
        return vertices, self._calculate_area(vertices)
    
    def _smooth_shape(self, vertices, iterations=3):
        """平滑形状，减少尖锐角度"""
        if len(vertices) < 3:
            return vertices
        
        smoothed = vertices.copy()
        
        for _ in range(iterations):
            # 使用更强的平滑：每个点都与其相邻点平均
            new_vertices = []
            n = len(smoothed)
            
            for i in range(n):
                # 获取相邻点（包括当前点）
                prev_idx = (i - 1) % n
                next_idx = (i + 1) % n
                
                # 计算平滑后的位置：当前点占50%，相邻点各占25%
                smooth_x = (0.5 * smoothed[i, 0] + 
                           0.25 * smoothed[prev_idx, 0] + 
                           0.25 * smoothed[next_idx, 0])
                smooth_y = (0.5 * smoothed[i, 1] + 
                           0.25 * smoothed[prev_idx, 1] + 
                           0.25 * smoothed[next_idx, 1])
                
                new_vertices.append([smooth_x, smooth_y])
            
            smoothed = np.array(new_vertices)
        
        return smoothed
    
    def _calculate_area(self, vertices):
        """计算多边形面积"""
        x, y = vertices[:, 0], vertices[:, 1]
        return 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))

    def generate_thermal_field(self):
        """生成目标mask"""
        x_coords = self.x_range.cpu().numpy()
        y_coords = self.y_range.cpu().numpy()
        x_img_size = len(x_coords)
        y_img_size = len(y_coords)
        mask_img = np.full((x_img_size, y_img_size), T0, dtype=np.uint8)
        
        return torch.tensor(mask_img, device=self.device, dtype=torch.float32)
    
    def generate_target_mask(self, vertices):
        """生成目标mask"""
        x_coords = self.x_range.cpu().numpy()
        y_coords = self.y_range.cpu().numpy()
        img_size = len(x_coords)
        mask_img = np.zeros((img_size, img_size), dtype=np.uint8)
        
        # 转换坐标 - 修复坐标转换逻辑
        img_vertices = []
        for vertex in vertices:
            # 将毫米坐标转换为网格索引
            x_idx = int((vertex[0] - x_coords[0]) / self.grid_resolution)
            y_idx = int((vertex[1] - y_coords[0]) / self.grid_resolution)
            
            # 确保索引在有效范围内
            x_idx = np.clip(x_idx, 0, img_size - 1)
            y_idx = np.clip(y_idx, 0, img_size - 1)
            
            img_vertices.append([x_idx, y_idx])
        
        # 确保有足够的点进行填充
        if len(img_vertices) < 3:
            print(f"Warning: Only {len(img_vertices)} vertices for mask generation")
            return torch.tensor(mask_img, device=self.device, dtype=torch.float32)
        
        # 填充多边形
        try:
            cv2.fillPoly(mask_img, [np.array(img_vertices, dtype=np.int32)], 1)
        except Exception as e:
            print(f"Warning: Mask generation failed: {e}")
            # 如果填充失败，尝试使用凸包
            try:
                hull = cv2.convexHull(np.array(img_vertices, dtype=np.int32))
                cv2.fillPoly(mask_img, [hull], 1)
            except:
                print("Warning: Convex hull also failed, using fallback")
        
        return torch.tensor(mask_img, device=self.device, dtype=torch.float32)
    
    def generate_boundary_points(self, target_mask, num_points=None):
        """从mask生成边界点 - 确保与mask完全匹配"""
        if num_points is None:
            num_points = self.config.num_boundary_points
        
        mask_np = target_mask.cpu().numpy().astype(np.uint8)
        contours, _ = cv2.findContours(mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return self._generate_fallback_points(num_points)
        
        # 使用最大轮廓
        largest_contour = max(contours, key=cv2.contourArea)
        epsilon = 0.01 * cv2.arcLength(largest_contour, True)
        approx_contour = cv2.approxPolyDP(largest_contour, epsilon, True)
        
        # 转换坐标 - 修复索引越界问题
        boundary_points = []
        x_coords = self.x_range.cpu().numpy()
        y_coords = self.y_range.cpu().numpy()
        
        for point in approx_contour:
            # 确保索引在有效范围内
            x_idx = np.clip(point[0][0], 0, len(x_coords) - 1)
            y_idx = np.clip(point[0][1], 0, len(y_coords) - 1)
            
            x_mm = x_coords[x_idx]
            y_mm = y_coords[y_idx]
            boundary_points.append([x_mm, y_mm])
        
        boundary_points = np.array(boundary_points)
        
        # 调整点数
        if len(boundary_points) != num_points:
            boundary_points = self._adjust_point_count(boundary_points, num_points)
        
        # 确保闭合
        if not np.allclose(boundary_points[0], boundary_points[-1]):
            boundary_points[-1] = boundary_points[0]
        
        # 添加z坐标
        boundary_points = np.column_stack([boundary_points, np.zeros(len(boundary_points))])
        return torch.tensor(boundary_points, device=self.device, dtype=torch.float32)
    
    def _generate_fallback_points(self, num_points):
        """生成备用边界点"""
        angles = np.linspace(0, 2*np.pi, num_points, endpoint=False)
        radius = 10.0  # 默认半径
        points = np.column_stack([
            radius * np.cos(angles),
            radius * np.sin(angles),
            np.zeros(num_points)
        ])
        return torch.tensor(points, device=self.device, dtype=torch.float32)
    
    def _adjust_point_count(self, points, target_num):
        """调整点数"""
        if len(points) < target_num:
            # 插值增加点数
            indices = np.linspace(0, len(points) - 1, target_num, dtype=int)
            return points[indices]
        else:
            # 均匀采样减少点数
            indices = np.linspace(0, len(points) - 1, target_num, dtype=int)
            return points[indices]
    
    def generate_training_instance(self, center_x=0, center_y=0, target_area_cm2=None):
        """生成训练实例"""
        # 生成形状和mask
        vertices, actual_area = self.generate_random_tumor_shape(center_x, center_y, target_area_cm2)
        target_mask = self.generate_target_mask(vertices)
        thermal_field = self.generate_thermal_field()
        
        # 直接使用顶点作为边界点，添加z坐标并转换为tensor
        boundary_points = np.column_stack([vertices, np.zeros(len(vertices))])  # 添加z坐标
        boundary_points = torch.tensor(boundary_points, device=self.device, dtype=torch.float32)
        
        return {
            'boundary_points': boundary_points,
            'target_mask': target_mask,
            'thermal_field': thermal_field,
            'vertices': vertices,
            'actual_area_cm2': actual_area / 100,
            'target_area_cm2': target_area_cm2 or (self.min_area_cm2 + self.max_area_cm2) / 2,
            'center': (center_x, center_y),
        }
    
    def generate_dataset(self, num_samples=80, randomize_center=True, randomize_area=True, save_path=None):
        """生成数据集"""
        dataset = []
        
        print(f"Generating {num_samples} tumor instances...")
        
        for i in range(num_samples):
            # ✅ 修复：训练时也使用中心(0,0)，确保与评估时一致
            if randomize_center:
                # 保持随机化选项，但默认使用中心位置
                max_radius = np.sqrt(self.max_area_cm2 * 100 / np.pi)
                max_offset = (self.config.simulation_domain_size - 2 * max_radius) / 2
                max_offset = max(0, max_offset)
                # 80%的概率使用中心位置，20%的概率随机分布
                if np.random.random() < 0.8:
                    center_x = center_y = 0  # 中心位置
                else:
                    center_x = np.random.uniform(-max_offset, max_offset)
                    center_y = np.random.uniform(-max_offset, max_offset)
            else:
                center_x = center_y = 0
                
            if randomize_area:
                target_area = np.random.uniform(self.min_area_cm2, self.max_area_cm2)
            else:
                target_area = (self.min_area_cm2 + self.max_area_cm2) / 2
                
            instance = self.generate_training_instance(center_x, center_y, target_area)
            dataset.append(instance)
            
            # 显示进度
            if (i + 1) % 10 == 0:
                print(f"Generated {i + 1}/{num_samples} instances")
        
        print(f"Dataset generation completed! Total instances: {len(dataset)}")
        
        # 保存数据集
        if save_path:
            self.save_dataset(dataset, save_path)
        
        return dataset
    
    def save_dataset(self, dataset, save_path):
        """保存数据集到文件"""
        
        # 确保目录存在
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        
        # 准备保存的数据
        save_data = {
            'dataset': dataset,
            'config': {
                'x_min': self.x_min,
                'x_max': self.x_max, 
                'y_min': self.y_min,
                'y_max': self.y_max,
                'grid_size_mm': self.grid_size_mm,
                'grid_resolution': self.grid_resolution,
                'min_area_cm2': self.min_area_cm2,
                'max_area_cm2': self.max_area_cm2,
                'min_vertices': self.min_vertices,
                'max_vertices': self.max_vertices
            },
            'generator_info': 'TumorDataGenerator v1.0'
        }
        
        # 保存到文件
        with open(save_path, 'wb') as f:
            pickle.dump(save_data, f)
        
        print(f"Dataset saved to: {save_path}")
        print(f"Dataset contains {len(dataset)} instances")
        
        # 显示数据集统计信息
        areas = [inst['actual_area_cm2'] for inst in dataset]
        point_counts = [inst['boundary_points'].shape[0] for inst in dataset]
        
        print(f"Area range: {min(areas):.2f} - {max(areas):.2f} cm²")
        print(f"Point count range: {min(point_counts)} - {max(point_counts)} points")
    
def load_dataset(load_path):
    """从文件加载数据集"""
    try:
        with open(load_path, 'rb') as f:
            save_data = pickle.load(f)
        dataset = save_data['dataset']
        data_config = save_data.get('config', {})
        return dataset, data_config
    except FileNotFoundError:
        return None

if __name__ == "__main__":
    # 测试生成器
    from config import Config
    
    config = Config()
    generator = TumorDataGenerator(config)
    visualize = Visualize(generator.x_min, generator.x_max, generator.y_min, generator.y_max)
    
    print("Testing tumor data generator...")
    
    # 生成示例数据
    sample_instance = generator.generate_training_instance()
    print(f"Generated tumor: {sample_instance['actual_area_cm2']:.2f}cm²")
    
    # 可视化单个实例
    visualize.visualize_tumor_data(sample_instance, save_path="dataset/sample_tumor.png")
    
    # 生成100个实例的训练数据集
    print("\n" + "="*50)
    print("Generating training dataset with 100 instances...")
    print("="*50)
    
    train_dataset = generator.generate_dataset(num_samples=200, save_path="dataset/training_data.pkl")
    
    # 可视化批量数据
    visualize.visualize_batch(train_dataset[:4], save_path="dataset/batch_samples.png")
    
    print("\n" + "="*50)
    print("Dataset generation completed!")
    print("="*50)
    
    # 验证数据集内容
    print(f"\nDataset verification:")
    print(f"- Total instances: {len(train_dataset)}")
    print(f"- First instance keys: {list(train_dataset[0].keys())}")
    print(f"- Boundary points shape: {train_dataset[0]['boundary_points'].shape}")
    print(f"- Target mask shape: {train_dataset[0]['target_mask'].shape}")
    print(f"- Sample area: {train_dataset[0]['actual_area_cm2']:.2f} cm²")
    
   
