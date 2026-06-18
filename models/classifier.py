"""
分类器模块：逻辑回归新闻分类器
"""
import os
import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


class NewsClassifier:
    """基于逻辑回归的新闻文本分类器"""

    def __init__(self, C: float = 1.0, max_iter: int = 2000, solver: str = "lbfgs",
                 random_state: int = 42):
        """
        初始化逻辑回归分类器

        Args:
            C: 正则化强度的倒数，越小正则化越强
            max_iter: 最大迭代次数
            solver: 优化算法（lbfgs适合多分类，liblinear适合二分类）
            random_state: 随机种子
        """
        self.model = LogisticRegression(
            C=C,
            max_iter=max_iter,
            solver=solver,
            multi_class="multinomial",  # 多分类使用softmax
            random_state=random_state,
            n_jobs=-1,
        )
        self.classes_ = None      # 训练后填充类别标签
        self.is_trained = False

    def train(self, X_train, y_train):
        """
        训练分类器

        Args:
            X_train: 训练集特征矩阵（TF-IDF稀疏矩阵）
            y_train: 训练集标签
        """
        self.model.fit(X_train, y_train)
        self.classes_ = self.model.classes_
        self.is_trained = True

    def predict(self, X) -> np.ndarray:
        """预测类别"""
        return self.model.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        """预测类别概率"""
        return self.model.predict_proba(X)

    def evaluate(self, X, y_true, class_names: list[str] = None) -> dict:
        """
        全面评估模型性能

        Args:
            X: 特征矩阵
            y_true: 真实标签
            class_names: 类别名称列表

        Returns:
            包含准确率、分类报告、混淆矩阵的字典
        """
        y_pred = self.predict(X)
        accuracy = accuracy_score(y_true, y_pred)
        cm = confusion_matrix(y_true, y_pred)
        report = classification_report(
            y_true, y_pred,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )
        return {
            "accuracy": accuracy,
            "confusion_matrix": cm,
            "classification_report": report,
            "y_pred": y_pred,
        }

    def save(self, path: str):
        """持久化模型到磁盘"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "NewsClassifier":
        """从磁盘加载模型"""
        with open(path, "rb") as f:
            return pickle.load(f)
