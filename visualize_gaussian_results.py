from config import Config
from simulator import HIFUSimulator

if __name__ == '__main__':
    print("🎯 HIFU治疗序列可视化工具")
    print("=" * 50)
    print("正在加载treatment_sequence.json...")
    print("将显示治疗序列在肿瘤中的标识和最终热剂量场")
    print("=" * 50)
    config = Config()
    simulator = HIFUSimulator(config)
    try:
        simulator.visualize_treatment_sequence()
        print("\n✅ 可视化完成！")
        print("📁 输出文件:")
        print("   - output/final_peak_temperature_field.txt (温度场数据)")
        print("   - output/final_dose_field.txt (剂量场数据)")
    except Exception as e:
        print(f"❌ 可视化失败: {str(e)}")
        print("请确保以下文件存在:")
        print("   - AIPlanSave.json (肿瘤区域信息)")
        print("   - evaluation_results_*/treatment_plan/treatment_sequence.json (治疗序列)")
   