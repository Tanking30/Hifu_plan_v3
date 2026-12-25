import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import parameters as params
from parameters import T0
from utils import to_cpu

def save_image(save_path):
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Image saved: {save_path}")

class Visualize:
    def __init__(self, x_min, x_max, y_min, y_max):
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max

    def move_viz_area_to_target_center(self, X, Y, target_mask, temperature_field = None, peak_thermal_field = None,boundary_mask=None, margin_mm=5.0):
        # 可视化范围按target_mask 的中心点调整外扩5毫米
        x_margin_mm = 5.0
        y_margin_mm = 5.0
        x_margin_idx = int(x_margin_mm / (X[0,1]-X[0,0]))  # 根据网格间距计算索引偏移量
        y_margin_idx = int(y_margin_mm / (Y[1,0]-Y[0,0]))  # 根据网格间距计算索引偏移量
        indices = (target_mask==1).nonzero(as_tuple=False)
        y_min_idx, y_max_idx = indices[:,0].cpu().min(), indices[:,0].cpu().max()
        x_min_idx, x_max_idx = indices[:,1].cpu().min(), indices[:,1].cpu().max()
        x_min_viz = max(0, x_min_idx - x_margin_idx)
        x_max_viz = min(X.shape[1]-1, x_max_idx + x_margin_idx)
        y_min_viz = max(0, y_min_idx - y_margin_idx)
        y_max_viz = min(Y.shape[0]-1, y_max_idx + y_margin_idx)
        #print(f"可视化范围: x[{x_min_viz}, {x_max_viz}], y[{y_min_viz}, {y_max_viz}]")
        X_viz = X[y_min_viz:y_max_viz+1, x_min_viz:x_max_viz+1]
        Y_viz = Y[y_min_viz:y_max_viz+1, x_min_viz:x_max_viz+1]
        target_mask_viz = target_mask[y_min_viz:y_max_viz+1, x_min_viz:x_max_viz+1]

        temperature_field_viz = temperature_field[y_min_viz:y_max_viz+1, x_min_viz:x_max_viz+1] if temperature_field is not None else None
        peak_thermal_field_viz = peak_thermal_field[y_min_viz:y_max_viz+1, x_min_viz:x_max_viz+1] if peak_thermal_field is not None else None
        boundary_mask_viz = boundary_mask[y_min_viz:y_max_viz+1, x_min_viz:x_max_viz+1] if boundary_mask is not None else None
        return X_viz, Y_viz, target_mask_viz, temperature_field_viz, peak_thermal_field_viz, boundary_mask_viz


    def visualize_tumor_treatment_temperature_field(self, X, Y, user_points, target_mask, temperature_field, peak_thermal_field, boundary_mask, save_path=None):
        """可视化肿瘤数据"""
        X, Y, target_mask, temperature_field, peak_thermal_field, boundary_mask = self.move_viz_area_to_target_center(
            X, Y, target_mask, temperature_field, peak_thermal_field, boundary_mask,margin_mm=5.0
        )
        peak_thermal_field = peak_thermal_field.cpu().numpy()
        temperature_field = temperature_field.cpu().numpy()
        mask = boundary_mask.cpu().numpy()
        # 绘制目标区域边框

        X_cpu, Y_cpu = to_cpu(X), to_cpu(Y)
        #print(f"网格X形状: {X_cpu.shape}, 网格Y形状: {Y_cpu.shape}")
        extent = [X_cpu.min(), X_cpu.max(), Y_cpu.min(), Y_cpu.max()]
        fig, axes = plt.subplots(1, 2, figsize=(20, 10))


        # 使用pcolormesh而不是imshow来确保正确的坐标映射

        tmp_axes = axes[0]
        # 1) 在底层用 imshow 显示目标掩码（或peak_thermal_field）
       
        tmp_axes.imshow(mask, cmap='Greens', origin='lower', extent=extent, alpha=0.9, zorder=1)
        im_temp = tmp_axes.pcolormesh(X_cpu, Y_cpu, temperature_field, cmap='hot', shading='auto', zorder=2, alpha=0.6)

        #显示0到100度的颜色条,并且显示标签
        plt.colorbar(im_temp, ax=tmp_axes, label='temprature (°C)', shrink=0.8)
       
        tmp_axes.set_title(f'thermal filed  {len(user_points)} points)')
        tmp_axes.set_xlabel('x (mm)'); 
        tmp_axes.set_ylabel('y (mm)')
        
        # 设置坐标轴范围
        tmp_axes.set_xlim(extent[0], extent[1])
        tmp_axes.set_ylim(extent[2], extent[3])

        # 标记所有治疗点
        for idx, (px, py, pz, pton, ptoff) in enumerate(user_points):
            tmp_axes.scatter(px, py, color='cyan', s=30, edgecolor='green', linewidth=1, alpha=0.8)
            tmp_axes.text(px+0.1, py+0.1, str(idx+1), color='green', fontsize=8, weight='bold')

        peak_tmp_axes = axes[1]
        # 1) 在底层用 imshow 显示目标掩码（或peak_thermal_field）
       
        peak_tmp_axes.imshow(mask, cmap='Greens', origin='lower', extent=extent, alpha=0.9, zorder=1)
        im_peak_temp = peak_tmp_axes.pcolormesh(X_cpu, Y_cpu, peak_thermal_field, cmap='hot', shading='auto', zorder=2, alpha=0.6)

        #显示0到100度的颜色条,并且显示标签
        plt.colorbar(im_peak_temp, ax=peak_tmp_axes, label='temprature (°C)', shrink=0.8)
       
        peak_tmp_axes.set_title(f'peak thermal filed  {len(user_points)} points)')
        peak_tmp_axes.set_xlabel('x (mm)'); 
        peak_tmp_axes.set_ylabel('y (mm)')
        
        # 设置坐标轴范围
        peak_tmp_axes.set_xlim(extent[0], extent[1])
        peak_tmp_axes.set_ylim(extent[2], extent[3])

        # 标记所有治疗点
        for idx, (px, py, pz, pton, ptoff) in enumerate(user_points):
            peak_tmp_axes.scatter(px, py, color='cyan', s=30, edgecolor='green', linewidth=1, alpha=0.8)
            peak_tmp_axes.text(px+0.1, py+0.1, str(idx+1), color='green', fontsize=8, weight='bold')
        plt.tight_layout()
        
        if save_path:
            save_image(save_path)
        else:
            plt.show()

    def visualize_tumor_data(self, instance, save_path=None):
        """可视化肿瘤数据"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # 左图：原始顶点
        if 'vertices' in instance:
            vertices = instance['vertices']
            axes[0].scatter(vertices[:, 0], vertices[:, 1], c='green', s=60, alpha=0.7, 
                            marker='s', label='Original Vertices')
            axes[0].plot(vertices[:, 0], vertices[:, 1], 'g-', alpha=0.5, linewidth=1)
            axes[0].set_title(f'Original Tumor Vertices ({len(vertices)} points)')
        else:
            axes[0].text(0.5, 0.5, 'No vertices data', ha='center', va='center', transform=axes[0].transAxes)
            axes[0].set_title('Original Tumor Vertices')
        
        axes[0].set_xlabel('X (mm)')
        axes[0].set_ylabel('Y (mm)')
        axes[0].grid(True, alpha=0.3)
        axes[0].set_aspect('equal')
        axes[0].legend()
        
        # 中图：目标mask
        target_mask = instance['target_mask'].cpu().numpy()
        
        im = axes[1].imshow(target_mask, cmap='Reds', origin='lower', 
                            extent=[self.x_min, self.x_max, self.y_min, self.y_max], vmin=0, vmax=1)
        axes[1].set_title('Target Area Mask')
        axes[1].set_xlabel('X (mm)')
        axes[1].set_ylabel('Y (mm)')
        plt.colorbar(im, ax=axes[1], ticks=[0, 1])
        
        # 右图：边界点 + mask
        axes[2].imshow(target_mask, cmap='Reds', origin='lower', 
                        extent=[self.x_min, self.x_max, self.y_min, self.y_max], vmin=0, vmax=1, alpha=0.7)
        axes[2].set_title('Boundary Points + Mask')
        axes[2].set_xlabel('X (mm)')
        axes[2].set_ylabel('Y (mm)')
        
        # 显示边界点（现在与顶点相同）
        contour_points = instance['boundary_points'].cpu().numpy()
        axes[2].scatter(contour_points[:, 0], contour_points[:, 1], c='blue', s=40, alpha=0.9, 
                        edgecolors='white', linewidth=1, label=f'Boundary Points ({len(contour_points)} points)')
        
        # 不再显示原始顶点，因为现在与边界点相同
        axes[2].legend()
        axes[2].set_aspect('equal')
        plt.tight_layout()
        
        if save_path:
            save_image(save_path)
        else:
            plt.show()

    def visualize_batch(self, instances, num_samples=4, save_path=None):
        """可视化批量数据"""
        num_samples = min(num_samples, len(instances))
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.ravel()
        
        
        for i in range(num_samples):
            instance = instances[i]
            contour_points = instance['boundary_points'].cpu().numpy()
            target_mask = instance['target_mask'].cpu().numpy()
            
            axes[i].imshow(target_mask, cmap='Reds', origin='lower',
                            extent=[self.x_min, self.x_max, self.y_min, self.y_max], vmin=0, vmax=1)
            axes[i].set_title(f'Sample {i+1}: {instance["actual_area_cm2"]:.1f}cm²')
            axes[i].scatter(contour_points[:, 0], contour_points[:, 1], c='blue', s=20, alpha=0.8)
            axes[i].set_aspect('equal')
        
        plt.tight_layout()
        
        if save_path:
            save_image(save_path)
        else:
            plt.show()

    def visualize_training_data(self, training_tracker, save_path):
        """可视化训练过程中的数据变化"""
        epochs = range(1, len(training_tracker["epoch_losses"]) + 1)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 损失曲线
        axes[0, 0].plot(epochs, training_tracker["epoch_losses"],  label='Training Loss')
        axes[0, 0].set_title('Loss over Epochs')
        axes[0, 0].set_xlabel('Epochs')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        
        # 开发集曲线
        axes[0, 1].plot(epochs, training_tracker.get("validation_losses", []), label="validation_losses")
        axes[0, 1].set_title('Validation loss over Epochs')
        axes[0, 1].set_xlabel('Epochs')
        axes[0, 1].set_ylabel('Validation Loss')
        
        # 测试集曲线
        axes[1, 0].plot(epochs, training_tracker.get("test_losses", []), label="test_losses")
        axes[1, 0].set_title('Test loss over Epochs')
        axes[1, 0].set_xlabel('Epochs')
        axes[1, 0].set_ylabel('Test Loss')

        # 学习率曲线
        axes[1, 1].plot(epochs, training_tracker["learning_rates"], 'g-')
        axes[1, 1].set_title('Learning Rate over Epochs')
        axes[1, 1].set_xlabel('Epochs')
        axes[1, 1].set_ylabel('Learning Rate')
        
        plt.tight_layout()
                
        if save_path:
            save_image(save_path)
        else:
            plt.show()

    def visualize_tumor_treatment_positions(self, treatment_result, save_path):
        """🚀 保存肿瘤治疗可视化 - 只显示肿瘤区域和治疗点分布"""
        fig, ax = plt.subplots(1, 1, figsize=(10, 8))
        
        # 获取数据
        positions = np.array([shot['position'].cpu() for shot in treatment_result['treatment_sequence']])
        target_mask = treatment_result['target_mask']
        if torch.is_tensor(target_mask):
            target_mask = target_mask.cpu().numpy()
        
        # 肿瘤区域和治疗点分布
        if len(positions) > 0:
            # 使用正确的坐标范围
            ax.imshow(target_mask, cmap='Blues', alpha=0.4, origin='lower', 
                      extent=[self.x_min, self.x_max, self.y_min, self.y_max])
            ax.set_xlim(self.x_min, self.x_max)
            ax.set_ylim(self.y_min, self.y_max)
            
     
            # 绘制边界（闭合）
            '''
            boundary_points = treatment_result['boundary_points']
            if torch.is_tensor(boundary_points):
                boundary_points = boundary_points.cpu().numpy()
            boundary_points_closed = np.vstack([boundary_points, boundary_points[0]])  # 闭合六边形
            ax.plot(boundary_points_closed[:, 0], boundary_points_closed[:, 1], 'b-', linewidth=4, alpha=0.9, label='boundry points')
            ax.fill(boundary_points_closed[:, 0], boundary_points_closed[:, 1], alpha=0.2, color='lightblue')
            '''
            # 绘制治疗点
            x_coords = positions[:, 0]
            y_coords = positions[:, 1]
            scatter = ax.scatter(x_coords, y_coords, c=range(len(positions)), 
                               cmap='viridis', s=50, alpha=0.8, edgecolors='black', linewidth=0.5)
            
            # 添加治疗点编号
            for i, (x, y) in enumerate(zip(x_coords, y_coords)):
                if i % 5 == 0:  # 每5个点显示一个编号
                    ax.annotate(f'{i}', (x, y), xytext=(5, 5), textcoords='offset points',
                              fontsize=8, alpha=0.7)
            
            ax.set_title(f'treatment points (total {len(positions)} points)', fontsize=14, fontweight='bold')
            ax.set_xlabel('X (mm)', fontsize=12)
            ax.set_ylabel('Y (mm)', fontsize=12)
            ax.grid(True, alpha=0.3)
            ax.legend()
            
            # 添加颜色条
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('treatment points', fontsize=10)
        
        plt.tight_layout()
        
        # 保存图像
  
        save_image(save_path)
        plt.close()
        
        print(f"   - 肿瘤治疗可视化: {save_path}")

    def visualize_treatment_path(self, treatment_result, save_path):
        """🚀 保存治疗路径可视化 - 增强版，在肿瘤图案中显示治疗点"""
        fig, axes = plt.subplots(1, 3, figsize=(20, 16))
        
        # 获取数据
        positions = np.array([shot['position'].cpu() for shot in treatment_result['treatment_sequence']])
        target_mask = treatment_result['target_mask'].cpu().numpy()
        if torch.is_tensor(target_mask):
            target_mask = target_mask.cpu().numpy()

        thermal_field = treatment_result["thermal_field"]
        if torch.is_tensor(thermal_field):
            thermal_field = thermal_field.cpu().numpy()
        
        # 1. 肿瘤图案中的治疗路径规划
        if len(positions) > 0:
            # 🚀 修复：显示正确的六边形肿瘤边界（从JSON数据）

            # 使用正确的坐标范围，确保肿瘤在中心
            axes[0].imshow(target_mask, cmap='Blues', alpha=0.4, origin='lower', 
                      extent=[self.x_min, self.x_max, self.y_min, self.y_max])
            axes[0].set_xlim(self.x_min, self.x_max)
            axes[0].set_ylim(self.y_min, self.y_max)
            
            '''
            # 绘制边界（闭合）
            boundary_points = treatment_result['boundary_points']
            #print(f"边界点数量: {boundary_points}")
            #print(f"Boundary points: {boundary_points}")
            if torch.is_tensor(boundary_points):
                boundary_points = boundary_points.cpu().numpy()
            boundary_points_closed = np.vstack([boundary_points, boundary_points[0]])  # 闭合六边形
            print(f"闭合边界点数量: {boundary_points_closed}")
            axes[0].plot(boundary_points[:, 0], boundary_points[:, 1], 'b-', linewidth=4, alpha=0.9, label='boundry points')
            #axes[0].fill(boundary_points_closed[:, 0], boundary_points_closed[:, 1], alpha=0.2, color='lightblue')
            '''
            # 绘制治疗点序列 - 增强显示效果
            colors = plt.cm.viridis(np.linspace(0, 1, len(positions)))
            for i, (pos, color) in enumerate(zip(positions, colors)):
                # 根据点是否在肿瘤内使用不同颜色
                x, y = int(pos[0]), int(pos[1])
                is_in_tumor = False
                if 0 <= x < target_mask.shape[1] and 0 <= y < target_mask.shape[0]:
                    is_in_tumor = target_mask[y, x] > 0
                
                point_color = 'red' if is_in_tumor else 'orange'
                axes[0].scatter(pos[0], pos[1], c=point_color, s=150, alpha=0.9, 
                                 edgecolors='black', linewidth=2)
                
                # 添加点编号（每3个点显示一次编号）
                if i % 3 == 0 or i < 15:
                    axes[0].annotate(f'{i+1}', (pos[0], pos[1]), xytext=(8, 8), 
                                       textcoords='offset points', fontsize=9, fontweight='bold',
                                       color='white', bbox=dict(boxstyle="round,pad=0.2", facecolor='black', alpha=0.7))
            
            # 连接治疗点
            axes[0].plot(positions[:, 0], positions[:, 1], 'k--', alpha=0.7, linewidth=2)
            
            # 标记起点和终点
            axes[0].scatter(positions[0, 0], positions[0, 1], c='green', s=400, marker='o', 
                              edgecolors='darkgreen', linewidth=4, label=f'start (point 1)')
            axes[0].scatter(positions[-1, 0], positions[-1, 1], c='purple', s=400, marker='s', 
                              edgecolors='purple', linewidth=4, label=f'end (point {len(positions)})')
        
        axes[0].set_title('Treatment Path Planning\n(red=inside tumor, origin=outside tumor)', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('X (mm)', fontsize=12)
        axes[0].set_ylabel('Y (mm)', fontsize=12)
        axes[0].grid(True, alpha=0.3)
        axes[0].set_aspect('equal')
        axes[0].legend(loc='upper right')
        
        # 2. 治疗点分布热图
        if len(positions) > 0:
            # 使用固定的坐标范围，确保与肿瘤中心对齐
            axes[1].scatter(positions[:, 0], positions[:, 1], c=range(len(positions)), 
                              cmap='viridis', s=100, alpha=0.8)
            axes[1].set_xlim(self.x_min, self.x_max)
            axes[1].set_ylim(self.y_min, self.y_max)
        
        axes[1].set_title('points distribution', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('X (mm)', fontsize=12)
        axes[1].set_ylabel('Y (mm)', fontsize=12)
        axes[1].grid(True, alpha=0.3)
        axes[1].set_aspect('equal')
        
        # 3. 最终温度场覆盖
        coverage_viz = thermal_field.copy()
        coverage_viz[target_mask > 0] *= 1.2  # 突出目标区域
        
        im2 = axes[2].imshow(coverage_viz, cmap='hot', origin='lower', 
                      extent=[self.x_min, self.x_max, self.y_min, self.y_max])
        axes[2].set_xlim(self.x_min, self.x_max)
        axes[2].set_ylim(self.y_min, self.y_max)
        axes[2].set_title(f'temperature field coverage\ncompletion rate: {treatment_result["completion_rate"]:.3f}', 
                            fontsize=14, fontweight='bold')
        axes[2].set_xlabel('X (mm)', fontsize=12)
        axes[2].set_ylabel('Y (mm)', fontsize=12)
        plt.colorbar(im2, ax=axes[2], label='temperature (°C)')
        
      
        plt.tight_layout()
        
        # 保存图像
        if save_path:
            save_image(save_path)
        else:
            plt.show()
        plt.close()

    def move_viz_area_to_user_points_center(self, X, Y, user_points, thermal_field = None, peak_thermal_field = None, margin_mm=5.0):
        """将可视化区域移动到用户点的中心"""
        # 可视化范围按target_mask 的中心点调整外扩5毫米
        x_margin_mm = 5.0
        y_margin_mm = 5.0
        x_margin_idx = int(x_margin_mm / (X[0,1]-X[0,0]))  # 根据网格间距计算索引偏移量
        y_margin_idx = int(y_margin_mm / (Y[1,0]-Y[0,0]))  # 根据网格间距计算索引偏移量
        
        # 计算用户点的边界（索引坐标）
        shot_points = np.array(user_points)
        print(f"shot points {shot_points[:,0].min(), shot_points[:,0].max()} {shot_points[:,1].min(), shot_points[:,1].max()}")

        x_min_idx, x_max_idx = (np.abs((X[0,:] - shot_points[:,0].min()))).argmin().item(), (np.abs((X[0,:] - shot_points[:,0].max()))).argmin().item()
        y_min_idx, y_max_idx  = (np.abs((Y[:,0] - shot_points[:,1].min()))).argmin().item(), (np.abs((Y[:,0] - shot_points[:,1].max()))).argmin().item()
        x_min_viz = max(0, x_min_idx - x_margin_idx)
        x_max_viz = min(X.shape[1]-1, x_max_idx + x_margin_idx)
        y_min_viz = max(0, y_min_idx - y_margin_idx)
        y_max_viz = min(Y.shape[0]-1, y_max_idx + y_margin_idx)
        print(f"可视化范围: x[{x_min_viz}, {x_max_viz}], y[{y_min_viz}, {y_max_viz}]")
        X_viz = X[y_min_viz:y_max_viz+1, x_min_viz:x_max_viz+1]
        Y_viz = Y[y_min_viz:y_max_viz+1, x_min_viz:x_max_viz+1]

        temperature_field_viz = thermal_field[y_min_viz:y_max_viz+1, x_min_viz:x_max_viz+1] if thermal_field is not None else None
        peak_thermal_field_viz = peak_thermal_field[y_min_viz:y_max_viz+1, x_min_viz:x_max_viz+1] if peak_thermal_field is not None else None
        return X_viz, Y_viz, temperature_field_viz, peak_thermal_field_viz

    def visualize_treatment_sequence_results(self, X, Y, temp_field, peak_temp_field, dose_field, user_points, total_time, save_path):
        """🎯 专门用于治疗序列可视化的绘图函数"""

        X_viz, Y_viz, temp_field_viz, peak_temp_field_viz = self.move_viz_area_to_user_points_center(
            X, Y, user_points, temp_field, peak_temp_field, margin_mm=5.0
        )
        extent_viz = [X_viz.min(), X_viz.max(), Y_viz.min(), Y_viz.max()]
        print(f"extent_viz {extent_viz}")
        fig, axes = plt.subplots(1, 3, figsize=(24, 8), dpi=150)
        ax_temp, ax_peak_temp, ax_dose = axes
        
        # 左：最终温度场
        print("🌡️ 绘制最终温度场...")
        plt.sca(ax_temp)
        
        # 使用pcolormesh而不是imshow来确保正确的坐标映射
        im1 = ax_temp.pcolormesh(X_viz, Y_viz, temp_field_viz, cmap='hot', shading='auto')
        fig.colorbar(im1, ax=ax_temp, label='temprature (°C)', shrink=0.5)
        ax_temp.set_title(f'final thermal filed (t={total_time:.1f}s, {len(user_points)} points)')
        ax_temp.set_xlabel('x (mm)'); ax_temp.set_ylabel('y (mm)')
        
        # 设置坐标轴范围
        ax_temp.set_xlim(extent_viz[0], extent_viz[1])
        ax_temp.set_ylim(extent_viz[2], extent_viz[3])

        
        # 标记所有治疗点
        for idx, (px, py, pz, pton, ptoff) in enumerate(user_points):
            ax_temp.scatter(px, py, color='cyan', s=30, edgecolor='green', linewidth=1, alpha=0.5)
            ax_temp.text(px+0.3, py+0.3, str(idx+1), color='green', fontsize=8, weight='bold')
        
        # 中：最终峰值温度场
        print("🌡️ 绘制最终温度场...")
        plt.sca(ax_peak_temp)
        
        
        # 使用pcolormesh而不是imshow来确保正确的坐标映射
        im2 = ax_peak_temp.pcolormesh(X_viz, Y_viz, peak_temp_field_viz, cmap='hot', shading='auto')
        fig.colorbar(im2, ax=ax_peak_temp, label='temprature (°C)', shrink=0.5)
        ax_peak_temp.set_title(f'final peak thermal filed (t={total_time:.1f}s, {len(user_points)} points)')
        ax_peak_temp.set_xlabel('x (mm)'); ax_peak_temp.set_ylabel('y (mm)')
        
        # 设置坐标轴范围
        ax_peak_temp.set_xlim(extent_viz[0], extent_viz[1])
        ax_peak_temp.set_ylim(extent_viz[2], extent_viz[3])

        
        # 标记所有治疗点
        for idx, (px, py, pz, pton, ptoff) in enumerate(user_points):
            ax_peak_temp.scatter(px, py, color='cyan', s=30, edgecolor='green', linewidth=1, alpha=0.8)
            ax_peak_temp.text(px+0.3, py+0.3, str(idx+1), color='green', fontsize=8, weight='bold')
        
        # 右：最终剂量场
        print("💊 绘制最终热剂量场...")
        extent = [X.min(), X.max(), Y.min(), Y.max()]
        plt.sca(ax_dose)
        
        # 获取剂量范围并处理异常值
        dose_min, dose_max = float(np.min(dose_field)), float(np.max(dose_field))
        print(f"剂量范围: {dose_min:.3f} ~ {dose_max:.3f} 分钟")
        
        # 如果数值异常大，使用安全范围
        if dose_max > 10000 or np.isnan(dose_max) or np.isinf(dose_max) or dose_max <= 0:
            if dose_max <= 0:
                dose_field_safe = np.zeros_like(dose_field) + 0.001
                dose_max = 1.0
                print("注意：剂量值全为0，可能是计算或坐标匹配问题")
            else:
                dose_field_safe = np.clip(dose_field, 0, 500)
                dose_max = 500
        else:
            dose_field_safe = dose_field
        # 使用白色背景
        ax_dose.set_facecolor('white')
        
        # 创建简洁的剂量显示 - 使用pcolormesh确保坐标正确
        ax_dose.pcolormesh(X, Y, np.zeros_like(dose_field_safe), 
                        cmap='Greys', vmin=0, vmax=1, alpha=0.0, shading='auto')
        
        ax_dose.set_title(f'final CEM43 thermal dose field (0~{total_time:.1f}s, {len(user_points)} points)')
        

        # 标记所有治疗点
        for idx, (px, py, pz, pton, ptoff) in enumerate(user_points):
            ax_dose.scatter(px, py, color='cyan', s=30, edgecolor='white', linewidth=1, alpha=0.8)
            if idx < 50:  # 只标记前50个点，避免过于拥挤
                ax_dose.text(px+0.3, py+0.3, str(idx+1), color='white', fontsize=8, weight='bold')
        
        # 绘制80和240分钟等高线
        contours_drawn = False
        if hasattr(params, 'SHOW_CONTOURS') and params.SHOW_CONTOURS:
            # 80分钟等高线 (绿色细线)
            if dose_max >= 80:
                CS_80 = ax_dose.contour(X, Y, dose_field_safe, levels=[80], colors=['green'], 
                                    linewidths=1.5, alpha=0.9)
                ax_dose.clabel(CS_80, inline=True, fontsize=10, fmt='80min')
                contours_drawn = True
            
            # 240分钟等高线 (红色细线)  
            if dose_max >= 240:
                CS_240 = ax_dose.contour(X, Y, dose_field_safe, levels=[240], colors=['red'], 
                                    linewidths=1.5, alpha=0.9)
                ax_dose.clabel(CS_240, inline=True, fontsize=10, fmt='240min')
                contours_drawn = True
            
            # 如果剂量值太小，显示提示
            if dose_max < 80:
                ax_dose.text(0, 0, f'Max CEM43: {dose_max:.1f}minute\n (No 80min contour)', 
                            ha='center', va='center', fontsize=12, 
                            bbox=dict(boxstyle="round,pad=0.5", facecolor='yellow', alpha=0.8))
        
        # 设置网格和边框
        ax_dose.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
        ax_dose.set_xlim(extent[0], extent[1])
        ax_dose.set_ylim(extent[2], extent[3])
        ax_dose.set_xlabel('x (mm)'); ax_dose.set_ylabel('y (mm)')
        
        # 添加治疗统计信息
        #stats_text = f'points: {len(user_points)}\n total time: {total_time:.1f}s\n average ton: {avg_ton:.2f}s\n average toff: {avg_toff:.2f}s'
        #fig.text(0.02, 0.02, stats_text, fontsize=10, 
        #         bbox=dict(boxstyle="round,pad=0.5", facecolor='lightblue', alpha=0.8))
        
        # 使用tight_layout
        plt.tight_layout()
        
        # 保存图像
        if save_path:
            save_image(save_path)
        else:
            plt.show()
        plt.close()