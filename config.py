"""
全局配置文件：数据路径、模型超参数、类别定义
"""

# ========== 路径配置 ==========
DATA_DIR = "data/THUCNews"          # 数据集根目录（原始数据）
TRAIN_DIR = "data/train"            # 训练集目录（分层抽样后）
TEST_DIR = "data/test"              # 测试集目录（分层抽样后）
OUTPUT_DIR = "output"               # 输出结果目录
MODEL_DIR = "output/model"          # 模型持久化目录
STOPWORDS_PATH = "stopwords.txt"    # 停用词表路径

# ========== 数据集配置 ==========
# 使用的新闻类别（THUCNews子集）
# 完整THUCNews有14类，此处选择8个常见且区分度较好的类别
CATEGORIES = [
    "财经",   # finance
    "科技",   # technology
    "体育",   # sports
    "娱乐",   # entertainment
    "教育",   # education
    "时政",   # politics
    "游戏",   # games
    "房产",   # real estate
]

# 每个类别最大样本数（限制总数以加快实验，设为0表示不限制）
MAX_SAMPLES_PER_CLASS = 2000

# 训练/测试分割比例
TEST_SIZE = 0.2
RANDOM_SEED = 42

# ========== TF-IDF参数 ==========
MAX_FEATURES = 5000        # TF-IDF最大特征词数
NGRAM_RANGE = (1, 2)       # n-gram范围

# ========== 逻辑回归超参数 ==========
LR_C = 1.0                 # 正则化强度的倒数（越小正则化越强）
LR_MAX_ITER = 2000         # 最大迭代次数
LR_SOLVER = "lbfgs"        # 优化器（lbfgs适合中小规模多分类）

# ========== 可视化参数 ==========
KEYWORD_TOP_K = 20          # 每条文本提取的关键词数量
FEATURE_TOP_K = 15          # 每个类别展示的Top特征词数量

# ========== 数据集下载源 ==========
THUCNEWS_URLS = [
    "https://github.com/nlp-demo/datasets/raw/master/THUCNews/THUCNews.zip",
]
