"""
特征提取模块：TF-IDF文本向量化与关键词提取
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class FeatureExtractor:
    """TF-IDF特征提取器"""

    def __init__(self, max_features: int = 5000, ngram_range: tuple = (1, 2)):
        """
        初始化TF-IDF向量化器

        Args:
            max_features: 最大特征词数量（取TF-IDF最高的前N个词作为特征）
            ngram_range: n-gram范围，(1,2) 表示使用1-gram和2-gram
        """
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=True,  # 使用 1+log(tf) 做平滑
            analyzer="word",
            token_pattern=r"(?u)\b\w+\b",
        )
        self.feature_names = None  # 特征词列表，fit 后填充

    def fit_transform(self, texts: list[str]):
        """
        拟合并转换文本为TF-IDF矩阵

        Args:
            texts: 预处理后的文本列表（空格分隔的词序列）

        Returns:
            TF-IDF稀疏特征矩阵
        """
        tfidf_matrix = self.vectorizer.fit_transform(texts)
        self.feature_names = self.vectorizer.get_feature_names_out()
        return tfidf_matrix

    def transform(self, texts: list[str]):
        """仅转换（使用已有词表），用于测试集"""
        return self.vectorizer.transform(texts)

    def get_feature_names(self) -> np.ndarray:
        """返回特征词名称数组"""
        return self.feature_names

    def get_keywords(self, texts: list[str], top_k: int = 20) -> list[list[tuple]]:
        """
        提取每条文本的Top-K关键词（按TF-IDF权重排序）

        Args:
            texts: 预处理后的文本列表
            top_k: 返回的关键词数量

        Returns:
            列表，每个元素为该文本的 [(词, 权重), ...]
        """
        tfidf_matrix = self.transform(texts)
        feature_names = self.feature_names
        results = []
        for i in range(tfidf_matrix.shape[0]):
            row = tfidf_matrix[i].toarray().flatten()
            top_indices = row.argsort()[-top_k:][::-1]
            keywords = [
                (feature_names[idx], float(row[idx]))
                for idx in top_indices if row[idx] > 0
            ]
            results.append(keywords)
        return results

    def get_top_features_per_class(
        self, tfidf_matrix, labels: np.ndarray, label_names: list[str], top_k: int = 15
    ) -> dict[str, list[tuple]]:
        """
        获取每个类别的Top-K特征词（按平均TF-IDF权重）

        Args:
            tfidf_matrix: TF-IDF特征矩阵
            labels: 类别标签（整数索引）
            label_names: 类别名称列表
            top_k: 每个类别返回的关键词数量

        Returns:
            {类别名: [(词, 平均权重), ...]}
        """
        feature_names = self.feature_names
        result = {}
        for label_idx, name in enumerate(label_names):
            mask = labels == label_idx
            if mask.sum() == 0:
                result[name] = []
                continue
            class_matrix = tfidf_matrix[mask]
            mean_weights = class_matrix.mean(axis=0).A1  # 平均TF-IDF
            top_indices = mean_weights.argsort()[-top_k:][::-1]
            result[name] = [
                (feature_names[idx], float(mean_weights[idx]))
                for idx in top_indices if mean_weights[idx] > 0
            ]
        return result
