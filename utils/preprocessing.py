"""
文本预处理模块：数据清洗、中文分词、去停用词
"""
import re
import jieba


class TextPreprocessor:
    """中文新闻文本预处理器"""

    def __init__(self, stopwords_path: str = "stopwords.txt"):
        """
        初始化预处理器

        Args:
            stopwords_path: 停用词表文件路径，每行一个停用词
        """
        self.stopwords = set()
        self._load_stopwords(stopwords_path)

    def _load_stopwords(self, path: str):
        """加载停用词表，同时补入基础中文停用词"""
        # 内置基础停用词（确保最常用的一定存在）
        builtin = {
            "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一",
            "一个", "上", "也", "很", "到", "说", "要", "去", "你", "会", "着",
            "没有", "看", "好", "自己", "这", "他", "她", "它", "们", "那", "些",
            "所", "为", "所以", "因为", "但是", "然而", "而且", "虽然", "如果",
            "可以", "还是", "又", "再", "能", "能够", "什么", "哪", "怎么", "怎样",
            "多少", "非常", "比较", "更", "最", "之", "将", "已", "被", "把",
            "让", "从", "对", "与", "及", "或", "但", "而", "且", "向", "以",
            "该", "此", "其", "只", "各", "可", "前", "后", "中", "等", "没",
            "做", "想", "用", "来", "过", "吧", "呢", "吗", "啊", "哦", "嗯",
            "呀", "哈", "嘛", "呗", "啦", "哟", "哎", "喂", "嘿", "哼", "哇"
        }
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    word = line.strip()
                    if word:
                        self.stopwords.add(word)
        except FileNotFoundError:
            pass
        self.stopwords.update(builtin)

    def clean_text(self, text: str) -> str:
        """
        清洗文本：去除标点符号、数字、英文字母、空白字符

        Args:
            text: 原始文本

        Returns:
            清洗后的文本（仅保留中文字符等有效内容）
        """
        # 去除HTML标签
        text = re.sub(r"<[^>]+>", "", text)
        # 去除URL链接
        text = re.sub(r"http[s]?://\S+", "", text)
        # 去除邮箱地址
        text = re.sub(r"\S+@\S+", "", text)
        # 保留中文、字母、数字，去除其余字符
        text = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]", " ", text)
        # 去除纯数字（孤立数字无分类意义）
        text = re.sub(r"\b\d+\b", " ", text)
        # 去除纯英文字母（孤立字母无分类意义）
        text = re.sub(r"\b[a-zA-Z]+\b", " ", text)
        # 压缩多余空白
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def segment(self, text: str) -> list[str]:
        """
        使用jieba进行中文分词

        Args:
            text: 清洗后的文本

        Returns:
            分词后的词语列表
        """
        return list(jieba.cut(text.strip()))

    def remove_stopwords(self, words: list[str]) -> list[str]:
        """
        过滤停用词及单字词

        Args:
            words: 分词列表

        Returns:
            去停用词后的有效词语列表
        """
        return [
            w for w in words
            if w not in self.stopwords and len(w.strip()) > 1
        ]

    def preprocess(self, text: str) -> str:
        """
        完整预处理流水线：清洗 → 分词 → 去停用词 → 空格连接

        Args:
            text: 原始文本

        Returns:
            预处理后的文本字符串（空格分隔的词序列）
        """
        text = self.clean_text(text)
        words = self.segment(text)
        words = self.remove_stopwords(words)
        return " ".join(words)

    def preprocess_batch(self, texts: list[str]) -> list[str]:
        """批量预处理"""
        return [self.preprocess(t) for t in texts]
