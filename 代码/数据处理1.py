import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 中文显示兼容设置（Windows/Mac通用）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示异常
plt.rcParams['figure.dpi'] = 120  # 图片分辨率

# 1. 加载数据集
df = pd.read_csv('creditcard.csv')

# 2. 统计类别数量与占比
class_counts = df['Class'].value_counts()
class_ratios = df['Class'].value_counts(normalize=True) * 100

# 3. 绘制柱状图
plt.figure(figsize=(8, 6))
bars = plt.bar(
    ['正常交易(Class=0)', '欺诈交易(Class=1)'],
    class_counts.values,
    color=['#2E86AB', '#E63946'],
    width=0.6
)

# 在柱子上标注样本数和占比
for bar, count, ratio in zip(bars, class_counts.values, class_ratios.values):
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width()/2,
        height + 600,
        f'{count}\n({ratio:.3f}%)',
        ha='center', va='bottom', fontsize=11
    )

# 图表格式设置
plt.title('信用卡欺诈数据集类别分布', fontsize=14, pad=20)
plt.ylabel('样本数量', fontsize=12)
plt.xlabel('交易类别', fontsize=12)
plt.grid(axis='y', alpha=0.3, linestyle='--')
plt.tight_layout()

# 保存图片（可直接插入报告）
plt.savefig('图1_类别分布柱状图.png', dpi=300, bbox_inches='tight')
plt.show()

# 打印量化结果
print("="*50)
print("数据集类别不平衡量化结果：")
print(f"总样本数：{df.shape[0]}")
print(f"正常交易数：{class_counts[0]}，占比 {class_ratios[0]:.3f}%")
print(f"欺诈交易数：{class_counts[1]}，占比 {class_ratios[1]:.3f}%")
print(f"正负样本比例：{round(class_counts[0]/class_counts[1], 1)}:1")
print("="*50)