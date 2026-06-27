# ===================== 前置必备代码（解决df未定义问题） =====================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 中文显示兼容设置
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示异常
plt.rcParams['figure.dpi'] = 120  # 图片分辨率

# 加载数据集（如果csv文件不在脚本同目录，请改成绝对路径，比如 r'C:\Users\32505\Downloads\creditcard.csv' ）
df = pd.read_csv('creditcard.csv')

# ===================== 第二部分：特征相关性热力图分析 =====================
# 1. 选取前15个PCA特征 + 类别标签，计算皮尔逊相关系数矩阵
selected_features = [f'V{i}' for i in range(1, 16)] + ['Class']
corr_matrix = df[selected_features].corr(method='pearson')

# 2. 绘制相关性热力图
plt.figure(figsize=(13, 11))
sns.heatmap(
    corr_matrix,
    annot=True,        # 显示相关系数数值
    fmt='.2f',         # 数值保留两位小数
    cmap='coolwarm',   # 配色方案（蓝负红正）
    center=0,          # 颜色中心为0
    square=True,       # 方格为正方形
    linewidths=0.5,    # 方格边框宽度
    cbar_kws={'shrink': 0.8, 'label': '皮尔逊相关系数'}
)

plt.title('前15个PCA特征与标签的皮尔逊相关性热力图', fontsize=14, pad=20)
plt.tight_layout()
plt.savefig('图2_特征相关性热力图.png', dpi=300, bbox_inches='tight')
plt.show()

# 3. 计算所有特征与欺诈标签的相关性，按绝对值排序
all_feature_corr = df.drop('Class', axis=1).corrwith(df['Class']).sort_values(key=abs, ascending=False)
print("="*60)
print("与欺诈标签相关性TOP10特征（绝对值从高到低）：")
print(all_feature_corr.head(10).round(4))
print("="*60)

# 4. 核心特征分布对比（验证特征可分性）
plt.figure(figsize=(10, 6))
sns.kdeplot(df[df['Class']==0]['V14'], label='正常交易', fill=True, alpha=0.5, linewidth=1.5)
sns.kdeplot(df[df['Class']==1]['V14'], label='欺诈交易', fill=True, alpha=0.5, linewidth=1.5)
plt.title('核心特征V14在两类交易中的分布对比', fontsize=14, pad=20)
plt.xlabel('V14特征值', fontsize=12)
plt.ylabel('概率密度', fontsize=12)
plt.legend()
plt.grid(alpha=0.3, linestyle='--')
plt.tight_layout()
plt.savefig('图3_核心特征分布对比.png', dpi=300, bbox_inches='tight')
plt.show()