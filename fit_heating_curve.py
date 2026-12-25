import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import parameters as params
import pandas as pd
import json
from simulator import A_t, device
from utils import ensure_tensor
import matplotlib.pyplot as plt

TREATMENT_PRESETS = params.TREATMENT_PRESETS[0]
T0 = params.T0

K_COOL = params.K_COOL
K_R = params.K_R
DELTA_T_MAX = params.DELTA_T_MAX

#加载xlsx 文件中采集的升温数据
def load_heating_data(file_path, sheet_name='8V'):
    data = pd.read_excel(file_path, sheet_name=sheet_name)

    time = data['时间(s)'].values 
    temp_data = data['温度(℃)'].values 
    return time, temp_data

# 定义升温拟合模型
class FitModel(nn.Module):
    def __init__(self, ton, toff):
        super(FitModel, self).__init__()
        # 固定的时间参数（不学习）
        self.ton = torch.tensor(ton)
        self.toff = torch.tensor(toff)

        # 初始常量（作为可学习参数的初值）
        self.T0 = torch.tensor(T0)
        # 将需要拟合的物理参数声明为 nn.Parameter（使其参与 autograd）
        # 初始化为基于默认值的小幅随机扰动，使训练起点随机化（仅对 K_R）
        self.K_R = nn.Parameter(torch.tensor(K_R, dtype=torch.float32) * (1.0 + 0.1 * torch.randn(1)))
        self.K_COOL = nn.Parameter(torch.tensor(K_COOL, dtype=torch.float32) * (1.0 + 0.1 * torch.randn(1)))
        self.DELTA_T_MAX = nn.Parameter(torch.tensor(DELTA_T_MAX, dtype=torch.float32) * (1.0 + 0.1 * torch.randn(1)))

    def forward(self, t):
        """中心温度曲线：指数加热+指数冷却，支持批量计算"""
        # 加热阶段
        heating_temp = self.T0 + self.DELTA_T_MAX * (1 - torch.exp(-self.K_R * t))
        # 冷却阶段
        T_peak = self.T0 + self.DELTA_T_MAX * (1 - torch.exp(-self.K_R * self.ton))
        cooling_temp = self.T0 + (T_peak - self.T0) * torch.exp(-self.K_COOL * (t - self.ton))

        # 根据时间选择加热或冷却
        temp = torch.where(t <= self.ton, heating_temp, cooling_temp)
        return temp


# 训练模型以拟合升温数据
def train_heating_curve(time_data, temp_data, ton, toff, epochs=5000, lr=0.1, sheet_name='8V'):
    model = FitModel(ton, toff)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    time_tensor = torch.tensor(time_data, dtype=torch.float32).unsqueeze(1)
    temp_tensor = torch.tensor(temp_data, dtype=torch.float32).unsqueeze(1)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(time_tensor)
        loss = criterion(outputs, temp_tensor)
        loss.backward()
        optimizer.step()

        if (epoch+1) % 100 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')

    plot_heating_curve(model, time_data, temp_data, ton, toff, sheet_name)
    return model

# 独立中心温度曲线
def plot_center_curve(ton=None, toff=None):
    HEATING_PARAMS = params.HEATING_PARAMS
    votages = list(HEATING_PARAMS.keys())
    # 从parameters获取默认参数
    if ton is None or toff is None:
        ton_default, toff_default, _ = params.get_treatment_params()
        #print(f"使用默认治疗参数: ton={ton_default}s, toff={toff_default}s")
        if ton is None: ton = ton_default
        if toff is None: toff = toff_default
    t_end = ton + toff
    ts = torch.linspace(0, t_end, 300, device=device)
    temps_1 = torch.stack([A_t(votages[0], t, ton, toff) for t in ts])
    temps_2 = torch.stack([A_t(votages[1], t, ton, toff) for t in ts])
    temps_3 = torch.stack([A_t(votages[2], t, ton, toff) for t in ts])
    ts_cpu = ts.cpu().numpy(); 

    plt.figure(figsize=params.CURVE_FIGURE_SIZE, dpi=params.FIGURE_DPI)
    plt.plot(ts_cpu, temps_1.cpu().numpy(), 'b-', linewidth=2, label=f'center temperature {votages[0]}')
    plt.plot(ts_cpu, temps_2.cpu().numpy(), 'g-', linewidth=2, label=f'center temperature {votages[1]}')
    plt.plot(ts_cpu, temps_3.cpu().numpy(), 'm-', linewidth=2, label=f'center temperature {votages[2]}')
    plt.axvline(x=ton, color='r', linestyle='--', alpha=0.8, label=f'heating end (t={ton}s)')
    plt.xlabel('time (s)'); plt.ylabel('temperature (°C)')
    plt.title('Center Temperature Curve')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    print("保存温度曲线图...")
    plt.savefig(f'docs/center_temp_curve_ton{ton}_toff{toff}.png', dpi=150, bbox_inches='tight')

    print("温度曲线绘制完成!")

def plot_heating_curve(model, time_data, temp_data, ton, toff, sheet_name):
    model.eval()
    time_tensor = torch.tensor(time_data, dtype=torch.float32).unsqueeze(1)
    with torch.no_grad():
        predicted_temp = model(time_tensor).squeeze().numpy()

    plt.figure(figsize=(10, 6))
    plt.plot(time_data, temp_data, 'ro', label='captured data')
    plt.plot(time_data, predicted_temp, 'b-', label='fitted curve')
    plt.xlabel('time (s)')
    plt.ylabel('temperature (℃)')
    plt.title(f'Heating Curve Fitting (ton={ton}, toff={toff})')
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(f'docs/temp_curve_ton{ton}_toff{toff}_{sheet_name}.png', dpi=150, bbox_inches='tight')


if __name__ == "__main__":
    import argparse
    argparse = argparse.ArgumentParser()
    argparse.add_argument("--train", action='store_true', help="训练并保存加热参数", default=False)
    arg = argparse.parse_args()

    ton = TREATMENT_PRESETS[0]  # 加热时间
    toff = TREATMENT_PRESETS[1]  # 冷却时间

    if arg.train:
        # 训练并保存加热参数
        trained_params = {}
        sheet_names = ['10V-深度50mm', '9V-深度30mm', '8V-深度20mm']

        for sheet_name in sheet_names:
            trained_params[sheet_name.split('-')[0]] = {}
            time_data, temp_data = load_heating_data("docs/功率升温数据-深度.xlsx", sheet_name=sheet_name)
            print(f"sheet_name {sheet_name} time_data {time_data} temp_data {temp_data}")
            model = train_heating_curve(time_data, temp_data, ton, toff, sheet_name=sheet_name)
            for name, param in model.named_parameters():
                trained_params[sheet_name.split('-')[0]][name] = param.data.item() if torch.is_tensor(param.data) else param.data
                print(f"{name}: {param.data}")

        with open('docs/heating_params.json', 'w') as f:
            json.dump(trained_params, f, indent=4)

    params.reload_heating_params()

    plot_center_curve(ton=0.3, toff=1.5)
    plot_center_curve(ton=0.5, toff=1.5)
    plot_center_curve(ton=2, toff=7)