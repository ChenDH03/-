# ===================== 1. 导入依赖库 =====================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# ===================== 2. 全局绘图设置 =====================
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 120
plt.rcParams['savefig.dpi'] = 300
sns.set_style("whitegrid", {"font.sans-serif": ['Microsoft YaHei', 'SimHei']})

# ===================== 3. 数据加载与预处理 =====================
df = pd.read_csv('creditcard.csv')

X = df.drop(['Class'], axis=1)
y = df['Class']
feature_names = X.columns.tolist()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42, stratify=y
)

pos_weight = (y == 0).sum() / (y == 1).sum()

# ===================== 4. 定义对比模型 =====================
baseline_model = XGBClassifier(
    n_estimators=100, max_depth=6, random_state=42,
    reg_alpha=0,
    use_label_encoder=False, eval_metric='logloss'
)

ours_model = XGBClassifier(
    n_estimators=100, max_depth=6, random_state=42,
    reg_alpha=0.8,
    scale_pos_weight=pos_weight * 1.2,
    use_label_encoder=False, eval_metric='logloss'
)

# ===================== 5. 训练模型并提取特征权重 =====================
print("正在训练模型并提取特征权重...")

baseline_model.fit(X_train, y_train)
ours_model.fit(X_train, y_train)

baseline_importance = baseline_model.feature_importances_
ours_importance = ours_model.feature_importances_

baseline_weight = baseline_importance / baseline_importance.sum()
ours_weight = ours_importance / ours_importance.sum()

# 按权重降序排列
sorted_idx_baseline = np.argsort(baseline_weight)[::-1]
sorted_baseline = baseline_weight[sorted_idx_baseline]

sorted_idx_ours = np.argsort(ours_weight)[::-1]
sorted_ours = ours_weight[sorted_idx_ours]

# ===================== 6. 合成一张图：上下双图对比 =====================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
x = np.arange(len(feature_names))

# 统一纵轴范围，保证对比公平
max_weight = max(sorted_baseline.max(), sorted_ours.max())

# 上图：原生梯度提升模型
ax1.bar(x, sorted_baseline, color='#4682B4', alpha=0.85, width=0.7)
ax1.set_title('(a) 原生梯度提升模型 特征权重分布', fontsize=13, pad=10, loc='left')
ax1.set_ylabel('归一化特征权重（贡献占比）', fontsize=11)
ax1.grid(axis='y', alpha=0.3, linestyle='--')
ax1.set_ylim(0, max_weight * 1.15)

# 下图：本文SACS-GBDT模型
ax2.bar(x, sorted_ours, color='#DC143C', alpha=0.85, width=0.7)
ax2.set_title('(b) 本文SACS-GBDT模型 特征权重分布', fontsize=13, pad=10, loc='left')
ax2.set_xlabel('特征（按权重降序排列）', fontsize=11)
ax2.set_ylabel('归一化特征权重（贡献占比）', fontsize=11)
ax2.grid(axis='y', alpha=0.3, linestyle='--')
ax2.set_ylim(0, max_weight * 1.15)

# 标注稀疏特征数量
zero_like_count = np.sum(sorted_ours < 0.01)

ax2.text(
    0.68, 0.82,
    f'权重<1%的特征数：{zero_like_count} / {len(feature_names)}',
    transform=ax2.transAxes,
    fontsize=11,
    bbox=dict(facecolor='white', alpha=0.9, edgecolor='#DC143C')
)

fig.suptitle('特征权重分布对比图', fontsize=15, y=0.98)

plt.tight_layout()
plt.savefig('图5_特征权重分布对比.png', bbox_inches='tight')
plt.show()

# ===================== 7. 输出量化结果 =====================
print("\n" + "="*60)
print("特征权重稀疏性量化结果：")
print(f"原生模型 - 前10个核心特征累计贡献占比：{sorted_baseline[:10].sum():.2%}")
print(f"本文模型 - 前10个核心特征累计贡献占比：{sorted_ours[:10].sum():.2%}")
print(f"本文模型 - 权重低于1%的弱贡献特征数量：{zero_like_count} / {len(feature_names)}")
print("="*60)