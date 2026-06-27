# ===================== 1. 导入依赖库 =====================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.metrics import precision_recall_curve, average_precision_score
from xgboost import XGBClassifier

# 过滤SVM收敛警告
warnings.filterwarnings("ignore", category=UserWarning)

# ===================== 2. 全局绘图设置（修复中文显示） =====================
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 120
plt.rcParams['savefig.dpi'] = 300
sns.set_style("whitegrid", {"font.sans-serif": ['Microsoft YaHei', 'SimHei']})

# ===================== 3. 数据加载与预处理 =====================
df = pd.read_csv("creditcard.csv")
X = df.drop(["Class"], axis=1)
y = df["Class"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42, stratify=y
)

pos_weight = (y == 0).sum() / (y == 1).sum()

# ===================== 4. 定义所有对比模型 =====================
models = {
    "逻辑回归(LR)": LogisticRegression(max_iter=1000, random_state=42),
    "支持向量机(SVM)": SVC(kernel="linear", probability=True, random_state=42, max_iter=10000),
    "CART决策树": DecisionTreeClassifier(random_state=42, max_depth=6),
    "随机森林(RF)": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=42),
    "原生GBDT": GradientBoostingClassifier(n_estimators=100, random_state=42, max_depth=6),
    "XGBoost": XGBClassifier(
        n_estimators=100, max_depth=6, random_state=42,
        use_label_encoder=False, eval_metric="logloss"
    ),
    "本文SACS-GBDT": XGBClassifier(
        n_estimators=100, max_depth=6, random_state=42,
        reg_alpha=0.8,
        scale_pos_weight=pos_weight * 1.2,
        use_label_encoder=False, eval_metric="logloss"
    )
}

# ===================== 5. 训练模型 + 计算PR指标 =====================
print("正在训练模型并计算PR曲线指标...")
pr_results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_score = model.predict_proba(X_test)[:, 1]
    # 计算PR曲线坐标与平均精度AP
    precision, recall, _ = precision_recall_curve(y_test, y_score)
    pr_auc = average_precision_score(y_test, y_score)
    pr_results[name] = {"precision": precision, "recall": recall, "ap": pr_auc}
    print(f"{name} 训练完成 | AP = {pr_auc:.4f}")

# ===================== 6. 绘制PR曲线对比图 =====================
plt.figure(figsize=(10, 8))

colors = ['#808080', '#FFA500', '#2E8B57', '#4682B4', '#9370DB', '#20B2AA', '#FF6347', '#DC143C']
linestyles = ['--', '-.', ':', '--', '-.', ':', '--', '-']

for i, (name, res) in enumerate(pr_results.items()):
    line_width = 2.2 if name == "本文SACS-GBDT" else 1.5
    plt.plot(
        res["recall"], res["precision"],
        color=colors[i],
        linestyle=linestyles[i],
        linewidth=line_width,
        label=f'{name} (AP = {res["ap"]:.4f})'
    )

# 绘制随机猜测基准线（不平衡场景下基准为正样本占比）
random_baseline = y_test.mean()
plt.axhline(
    y=random_baseline, color='k', linestyle='--', lw=1, alpha=0.6,
    label=f'随机猜测基准 (AP={random_baseline:.4f})'
)

# 图表格式设置
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('召回率 (Recall)', fontsize=12)
plt.ylabel('精确率 (Precision)', fontsize=12)
plt.title('不同分类方法的PR曲线对比', fontsize=15, pad=20)
plt.legend(loc="upper right", fontsize=10, frameon=True, shadow=True)
plt.grid(alpha=0.3, linestyle='--')
plt.tight_layout()

# 保存高清图片
plt.savefig('图4_不同方法PR曲线对比.png', bbox_inches='tight')
plt.show()
print("\nPR曲线图片已保存到当前文件夹！")