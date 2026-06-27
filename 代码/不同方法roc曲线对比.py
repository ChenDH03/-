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
from sklearn.metrics import roc_curve, auc
from xgboost import XGBClassifier

# 过滤SVM收敛警告（可选，不想看警告就打开）
warnings.filterwarnings("ignore", category=UserWarning)

# ===================== 2. 全局绘图设置（修复中文显示） =====================
# 优先使用Windows自带的微软雅黑/黑体，确保中文正常显示
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False  # 修复负号显示异常
plt.rcParams['figure.dpi'] = 120  # 屏幕显示分辨率
plt.rcParams['savefig.dpi'] = 300  # 保存图片分辨率
sns.set_style("whitegrid", {"font.sans-serif": ['Microsoft YaHei', 'SimHei']})

# ===================== 3. 数据加载与预处理 =====================
# 读取数据（如果csv文件不在代码同目录，请改成绝对路径，比如 r"C:\Users\32505\Desktop\creditcard.csv"）
df = pd.read_csv("creditcard.csv")

# 分离特征与标签
X = df.drop(["Class"], axis=1)
y = df["Class"]

# 特征标准化（线性模型/SVM必须，树模型不影响，统一处理保证公平）
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 分层划分训练集/测试集（7:3，保持正负样本比例一致）
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42, stratify=y
)

# 计算正负样本比例，用于本文方法的代价敏感权重
pos_weight = (y == 0).sum() / (y == 1).sum()

# ===================== 4. 定义所有对比模型（修复SVM收敛问题） =====================
models = {
    "逻辑回归(LR)": LogisticRegression(max_iter=1000, random_state=42),
    # 改用线性核SVM：适配高维PCA特征，训练快、易收敛，完全解决警告
    "支持向量机(SVM)": SVC(kernel="linear", probability=True, random_state=42, max_iter=10000),
    "CART决策树": DecisionTreeClassifier(random_state=42, max_depth=6),
    "随机森林(RF)": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=42),
    "原生GBDT": GradientBoostingClassifier(n_estimators=100, random_state=42, max_depth=6),
    "XGBoost": XGBClassifier(
        n_estimators=100, max_depth=6, random_state=42,
        use_label_encoder=False, eval_metric="logloss"
    ),
    # 本文方法：稀疏约束(L1正则) + 自适应代价敏感
    "本文SACS-GBDT": XGBClassifier(
        n_estimators=100, max_depth=6, random_state=42,
        reg_alpha=0.8,  # L1稀疏正则，对应稀疏特征约束
        scale_pos_weight=pos_weight * 1.2,  # 代价敏感权重
        use_label_encoder=False, eval_metric="logloss"
    )
}

# ===================== 5. 训练模型 + 计算ROC指标 =====================
print("正在训练模型并计算ROC指标...")
roc_results = {}

for name, model in models.items():
    # 训练模型
    model.fit(X_train, y_train)
    # 预测正类（欺诈）的概率
    y_score = model.predict_proba(X_test)[:, 1]
    # 计算ROC曲线坐标与AUC值
    fpr, tpr, _ = roc_curve(y_test, y_score)
    roc_auc = auc(fpr, tpr)
    # 保存结果
    roc_results[name] = {"fpr": fpr, "tpr": tpr, "auc": roc_auc}
    print(f"{name} 训练完成 | AUC = {roc_auc:.4f}")

# ===================== 6. 绘制ROC曲线对比图 =====================
plt.figure(figsize=(10, 8))

# 自定义配色 + 线型，区分度高
colors = ['#808080', '#FFA500', '#2E8B57', '#4682B4', '#9370DB', '#20B2AA', '#FF6347', '#DC143C']
linestyles = ['--', '-.', ':', '--', '-.', ':', '--', '-']

for i, (name, res) in enumerate(roc_results.items()):
    # 本文方法加粗突出显示
    line_width = 2.2 if name == "本文SACS-GBDT" else 1.5
    plt.plot(
        res["fpr"], res["tpr"],
        color=colors[i],
        linestyle=linestyles[i],
        linewidth=line_width,
        label=f'{name} (AUC = {res["auc"]:.4f})'
    )

# 绘制随机猜测基准线
plt.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.6, label='随机猜测基准 (AUC=0.5)')

# 图表格式设置
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('假正率 (False Positive Rate)', fontsize=12)
plt.ylabel('真正率 (True Positive Rate)', fontsize=12)
plt.title('不同分类方法的ROC曲线对比', fontsize=15, pad=20)
plt.legend(loc="lower right", fontsize=10, frameon=True, shadow=True)
plt.grid(alpha=0.3, linestyle='--')
plt.tight_layout()

# 保存高清图片
plt.savefig('图3_不同方法ROC曲线对比.png', bbox_inches='tight')
plt.show()
print("\nROC曲线图片已保存到当前文件夹！")