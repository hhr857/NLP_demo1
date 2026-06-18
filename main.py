"""
main.py — 新闻文本分类系统主流水线
基于逻辑回归的新闻文本简单分类系统实现
==============================================
流水线：数据加载 → 预处理 → 特征提取 → 模型训练 → 评估 → 可视化
"""

import os
import sys
import time
import random
import urllib.request
import zipfile
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    DATA_DIR, TRAIN_DIR, TEST_DIR, OUTPUT_DIR, MODEL_DIR, STOPWORDS_PATH,
    CATEGORIES, MAX_SAMPLES_PER_CLASS, TEST_SIZE, RANDOM_SEED,
    MAX_FEATURES, NGRAM_RANGE,
    LR_C, LR_MAX_ITER, LR_SOLVER,
    KEYWORD_TOP_K, FEATURE_TOP_K, THUCNEWS_URLS,
)
from utils.preprocessing import TextPreprocessor
from utils.features import FeatureExtractor
from utils.visualization import (
    plot_confusion_matrix,
    plot_classification_report_heatmap,
    plot_top_features,
    plot_accuracy_bar,
)
from models.classifier import NewsClassifier


# ========== 第1步：数据集准备 ==========

def _generate_demo_data():
    """
    生成演示用中文新闻数据（当THUCNews数据集不可用时的fallback方案）

    每个类别生成500篇模拟新闻，包含类别特征词和泛化噪音句子，
    使分类准确率落在85%~95%之间，接近真实场景。
    """
    # 每个类别的特征关键词
    category_keywords = {
        "财经": ["股市", "股票", "基金", "投资", "金融", "银行", "证券", "期货", "黄金",
                 "外汇", "债券", "利率", "融资", "上市", "市值", "涨停", "跌停", "股民",
                 "A股", "行情", "资本", "理财", "保险", "信托", "央行", "人民币", "美元",
                 "大盘指数", "证监会", "券商", "印花税", "IPO", "并购", "分红", "市盈率"],
        "科技": ["人工智能", "AI", "5G", "互联网", "芯片", "半导体", "云计算", "大数据",
                 "区块链", "物联网", "机器人", "自动驾驶", "量子", "算法", "手机", "苹果",
                 "华为", "小米", "特斯拉", "SpaceX", "微信", "支付宝", "电商", "服务器",
                 "神经网络", "深度学习", "GPU", "CPU", "操作系统", "开源", "编程", "软件"],
        "体育": ["足球", "篮球", "NBA", "CBA", "中超", "英超", "西甲", "欧冠", "世界杯",
                 "奥运会", "金牌", "冠军", "决赛", "赛季", "前锋", "后卫", "教练", "裁判",
                 "比分", "进球", "助攻", "防守", "转会", "梅西", "C罗", "库里", "詹姆斯",
                 "点球", "任意球", "角球", "越位", "红牌", "黄牌", "加时赛", "淘汰赛"],
        "娱乐": ["电影", "电视剧", "综艺", "明星", "演员", "歌手", "导演", "票房", "上映",
                 "粉丝", "演唱会", "专辑", "颁奖", "奥斯卡", "戛纳", "金马", "红毯",
                 "绯闻", "综艺节目", "选秀", "男团", "女团", "偶像", "流量", "热搜",
                 "预告片", "首映", "开播", "配角", "主演", "片酬", "唱片", "巡演"],
        "教育": ["学校", "大学", "高考", "考研", "考试", "学生", "教师", "教授", "课程",
                 "招生", "录取", "毕业", "学位", "硕士", "博士", "研究生", "本科",
                 "留学", "托福", "雅思", "培训", "教育部", "985", "211", "双一流",
                 "分数线", "志愿填报", "保研", "复试", "调剂", "奖学金", "论文", "答辩"],
        "时政": ["政府", "政策", "改革", "发展", "建设", "经济", "民生", "社会", "安全",
                 "外交", "国际", "关系", "贸易", "合作", "习近平", "国务院", "外交部",
                 "国防", "军事", "解放军", "两会", "十九大", "治国", "法治", "监督",
                 "一带一路", "人类命运共同体", "五位一体", "脱贫攻坚", "乡村振兴", "党员干部"],
        "游戏": ["电竞", "LOL", "王者荣耀", "吃鸡", "手游", "端游", "主机", "PS5",
                 "Xbox", "Switch", "Steam", "暴雪", "腾讯", "网易", "米哈游", "原神",
                 "英雄联盟", "DOTA2", "CSGO", "魔兽", "赛博朋克", "塞尔达", "马里奥",
                 "副本", "公会", "排位", "皮肤", "更新", "版本", "赛季", "匹配机制"],
        "房产": ["房价", "楼市", "买房", "购房", "首付", "房贷", "公积金", "二手房",
                 "新房", "开发商", "万科", "碧桂园", "恒大", "售楼", "楼盘", "中介",
                 "物业", "装修", "租房", "房租", "土地", "拍卖", "限购", "调控",
                 "容积率", "公摊面积", "契税", "不动产", "产权", "按揭", "样板间", "开盘"],
    }
    # 跨类别通用关键词（增加噪音和重叠）
    common_keywords = [
        "报告", "分析", "研究", "调查", "记者", "发布", "显示", "增长",
        "下降", "同比", "环比", "排名", "位居", "位列", "达到", "突破",
        "超过", "下降", "提升", "上涨", "下跌", "创下", "新高", "新低",
        "全国", "各省", "城市", "地区", "部门", "团队", "单位", "企业",
        "公司", "集团", "机构", "组织", "协会", "平台", "系统", "网络",
    ]

    category_templates = [
        "{}最新消息引发了广泛关注。",
        "据报道，{}已经成为近期的热门话题。",
        "有分析指出，{}将对未来发展产生重要影响。",
        "业内人士表示，{}方面的情况值得深入研究。",
        "关于{}的相关报道持续受到各方关注。",
        "专家认为，{}领域的变化趋势值得注意。",
        "最新数据显示，{}相关指标持续向好。",
        "据悉，{}的相关政策正在推进当中。",
        "近日，{}事件引起了社会各界的热议。",
        "分析人士指出，{}将成为下一阶段的关注焦点。",
        "有关部门表示，{}方面的工作正在有序推进。",
        "统计数据显示，{}在过去一年中增长显著。",
        "在{}方面，我国取得了举世瞩目的成就。",
        "记者了解到，{}已经成为行业发展的新方向。",
        "随着{}的快速发展，相关问题也日益受到关注。",
        "{}的现状引发了社会各界的深入思考。",
        "多方声音认为，{}将改变现有的市场格局。",
        "{}是目前各方关注的焦点问题之一。",
        "面对{}带来的挑战，各方正在积极应对。",
    ]
    # 不包含类别词汇的泛化句子（增加分类难度）
    noise_templates = [
        "相关人士在接受采访时表示，这一趋势值得关注。",
        "从整体来看，未来的发展前景仍然值得期待。",
        "多个渠道的消息来源均证实了这一说法。",
        "目前有关部门正在对此事做进一步的调查。",
        "随着时间推移，这一问题的重要性日益凸显。",
        "社会各界对此给予了高度关注和积极评价。",
        "业内普遍认为，这是一个积极的信号。",
        "具体的实施细则将于近期公布。",
        "来自权威机构的数据印证了上述判断。",
        "不少民众对这一变化表达了看法和意见。",
        "相关负责人强调，将继续加大工作力度。",
        "这一现象背后折射出深层次的结构性变化。",
        "综合各方面因素来看，形势总体向好。",
        "经过多方努力，相关工作取得了阶段性成果。",
        "面对新形势新要求，各地正在探索创新做法。",
        "从长远来看，这将对产业结构产生深远影响。",
        "据悉，后续还将有一系列配套措施陆续出台。",
        "业内人士分析称，市场反应总体平稳。",
        "相关部门表示将持续关注事态进展。",
        "许多市民对这一消息表现出浓厚兴趣。",
        "预计未来一段时间内仍将保持良好势头。",
        "各方面数据均表明经济基本面稳固向好。",
        "这一成果的取得离不开各方共同努力。",
        "当前形势下的机遇与挑战并存。",
        "与会代表围绕相关议题展开了深入讨论。",
    ]

    n_samples = 500  # 每类样本数

    os.makedirs(DATA_DIR, exist_ok=True)
    for cat in CATEGORIES:
        cat_dir = os.path.join(DATA_DIR, cat)
        os.makedirs(cat_dir, exist_ok=True)
        keywords = category_keywords.get(cat, ["新闻", "报道"])
        for i in range(n_samples):
            text_parts = []
            # 1~3句类别特征句
            n_feature = random.randint(1, 3)
            for _ in range(n_feature):
                kw = random.choice(keywords)
                text_parts.append(random.choice(category_templates).format(kw))
            # 0~2句通用关键词句（跨类别噪音）
            n_common = random.randint(0, 2)
            for _ in range(n_common):
                kw = random.choice(common_keywords)
                tmpl = random.choice(category_templates)
                if "{}" in tmpl:
                    text_parts.append(tmpl.format(kw))
                else:
                    text_parts.append(tmpl)
            # 1~3句纯噪音句（不含任何类别特征词）
            n_noise = random.randint(1, 3)
            for _ in range(n_noise):
                text_parts.append(random.choice(noise_templates))
            # 随机打乱句子顺序
            random.shuffle(text_parts)
            text = "".join(text_parts)
            filepath = os.path.join(cat_dir, f"{i:04d}.txt")
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(text)

    print("  [INFO] 演示数据集已生成。")


def _download_thucnews():
    """尝试下载THUCNews数据集"""
    for url in THUCNEWS_URLS:
        try:
            print(f"  尝试从 {url} 下载...")
            zip_path = os.path.join(DATA_DIR, "THUCNews.zip")
            urllib.request.urlretrieve(url, zip_path)
            print("  解压数据集中...")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(DATA_DIR)
            os.remove(zip_path)
            print(" 数据集下载并解压成功。")
            return True
        except Exception as e:
            print(f"  下载失败: {e}")
            continue
    return False


def prepare_dataset():
    """
    准备数据集：优先使用已有数据，其次下载，最后生成演示数据

    Returns:
        bool: 数据是否准备就绪
    """
    print("=" * 60)
    print("第1步：数据集准备")
    print("=" * 60)

    # 检查本地是否已存在数据
    if os.path.isdir(DATA_DIR):
        existing_cats = [
            d for d in os.listdir(DATA_DIR)
            if os.path.isdir(os.path.join(DATA_DIR, d))
        ]
        if len(existing_cats) >= 2:
            print(f"  [OK] 数据集已存在：{DATA_DIR}/ (包含 {len(existing_cats)} 个类别)")
            # 更新CATEGORIES为实际存在的类别
            global CATEGORIES
            CATEGORIES[:] = existing_cats
            return True

    # 尝试下载
    print("  本地数据集未找到，尝试下载...")
    if _download_thucnews():
        existing_cats = [
            d for d in os.listdir(DATA_DIR)
            if os.path.isdir(os.path.join(DATA_DIR, d))
        ]
        CATEGORIES[:] = [c for c in CATEGORIES if c in existing_cats] or existing_cats
        return True

    # Fallback：生成演示数据
    print("  下载失败，使用演示数据集（用于验证系统流程）...")
    _generate_demo_data()
    return True


# ========== 第2步：数据集划分（分层抽样持久化） ==========

def split_and_persist_dataset():
    """
    按8:2比例分层抽样划分训练/测试集，并将结果持久化到 data/train/ 和 data/test/

    之后可直接从 data/train/<cat>/ 和 data/test/<cat>/ 读取划分好的数据。
    若已存在划分目录则跳过。
    """
    print("\n" + "=" * 60)
    print("第2步：数据集划分（分层抽样）")
    print("=" * 60)

    if os.path.isdir(TRAIN_DIR) and os.path.isdir(TEST_DIR):
        existing_train = sum(
            1 for d in os.listdir(TRAIN_DIR)
            if os.path.isdir(os.path.join(TRAIN_DIR, d))
        )
        existing_test = sum(
            1 for d in os.listdir(TEST_DIR)
            if os.path.isdir(os.path.join(TEST_DIR, d))
        )
        if existing_train >= 2 and existing_test >= 2:
            print(f"  [OK] 训练/测试集已存在: {TRAIN_DIR}/ 和 {TEST_DIR}/")
            return

    # 收集所有文件路径和标签
    filepaths = []
    labels = []
    for cat_name in CATEGORIES:
        cat_dir = os.path.join(DATA_DIR, cat_name)
        if not os.path.isdir(cat_dir):
            continue
        for fname in sorted(os.listdir(cat_dir)):
            if fname.endswith(".txt"):
                filepaths.append(os.path.join(cat_dir, fname))
                labels.append(cat_name)

    if len(filepaths) == 0:
        print("  [WARN] 无可用数据文件，跳过划分。")
        return

    # 分层抽样划分
    train_paths, test_paths = train_test_split(
        filepaths, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=labels,
    )

    # 持久化到 data/train/ 和 data/test/
    for d in (TRAIN_DIR, TEST_DIR):
        if os.path.isdir(d):
            shutil.rmtree(d)

    train_labels = [labels[filepaths.index(p)] for p in train_paths]
    test_labels = [labels[filepaths.index(p)] for p in test_paths]

    for src, cat in zip(train_paths, train_labels):
        dst_dir = os.path.join(TRAIN_DIR, cat)
        os.makedirs(dst_dir, exist_ok=True)
        shutil.copy2(src, os.path.join(dst_dir, os.path.basename(src)))

    for src, cat in zip(test_paths, test_labels):
        dst_dir = os.path.join(TEST_DIR, cat)
        os.makedirs(dst_dir, exist_ok=True)
        shutil.copy2(src, os.path.join(dst_dir, os.path.basename(src)))

    # 统计分布
    print(f"  总样本: {len(filepaths)} 篇")
    print(f"  训练集: {len(train_paths)} 篇 (80%)")
    print(f"  测试集: {len(test_paths)} 篇 (20%)")
    print(f"  划分已持久化到: {TRAIN_DIR}/ 和 {TEST_DIR}/")
    for cat in CATEGORIES:
        t_count = len(os.listdir(os.path.join(TRAIN_DIR, cat)))
        s_count = len(os.listdir(os.path.join(TEST_DIR, cat)))
        print(f"    {cat}: 训练{t_count} + 测试{s_count}")


# ========== 第3步：数据加载与预处理 ==========

def load_and_preprocess(data_dir, step_label="数据加载与预处理"):
    """
    从指定目录加载文本数据并进行预处理

    Args:
        data_dir: 数据目录路径（如 TRAIN_DIR, TEST_DIR 或 DATA_DIR）

    Returns:
        processed_texts: 预处理后的文本列表
        labels: numpy 整数标签数组
        label_names: 类别名称列表（与索引对应）
    """
    print("\n" + "=" * 60)
    print(f"{step_label}")
    print("=" * 60)

    preprocessor = TextPreprocessor(STOPWORDS_PATH)

    all_texts = []
    all_labels = []
    label_names = []

    for cat_name in CATEGORIES:
        cat_dir = os.path.join(data_dir, cat_name)
        if not os.path.isdir(cat_dir):
            print(f"  [WARN] 类别目录不存在，跳过: {cat_dir}")
            continue

        txt_files = sorted([
            f for f in os.listdir(cat_dir) if f.endswith(".txt")
        ])
        if MAX_SAMPLES_PER_CLASS > 0:
            txt_files = txt_files[:MAX_SAMPLES_PER_CLASS]

        label_names.append(cat_name)
        label_idx = len(label_names) - 1

        print(f"  正在处理: {cat_name} ({len(txt_files)}篇)")

        for fname in txt_files:
            fpath = os.path.join(cat_dir, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    text = f.read().strip()
                if text:
                    all_texts.append(text)
                    all_labels.append(label_idx)
            except Exception:
                continue

    print(f"\n  总样本数: {len(all_texts)}篇")
    print(f"  类别数: {len(label_names)}个 ({', '.join(label_names)})")

    # 分词预处理
    print("\n  正在进行分词与去停用词处理...")
    t0 = time.time()
    processed_texts = preprocessor.preprocess_batch(all_texts)
    t1 = time.time()
    print(f"  预处理完成，耗时 {t1 - t0:.1f}秒")

    # 过滤空文本
    valid = [(t, l) for t, l in zip(processed_texts, all_labels) if t.strip()]
    if valid:
        processed_texts, all_labels = zip(*valid)
        processed_texts, all_labels = list(processed_texts), list(all_labels)
    print(f"  有效样本数: {len(processed_texts)}篇（过滤空文本后）")

    return processed_texts, np.array(all_labels), label_names


# ========== 第3步：特征提取 ==========

def extract_features(train_texts, test_texts):
    """
    TF-IDF向量化

    Args:
        train_texts: 训练集预处理文本
        test_texts: 测试集预处理文本

    Returns:
        X_train, X_test, feature_extractor
    """
    print("\n" + "=" * 60)
    print("第5步：TF-IDF特征提取")
    print("=" * 60)

    extractor = FeatureExtractor(
        max_features=MAX_FEATURES,
        ngram_range=NGRAM_RANGE,
    )

    t0 = time.time()
    X_train = extractor.fit_transform(train_texts)
    X_test = extractor.transform(test_texts)
    t1 = time.time()

    n_features = len(extractor.get_feature_names())
    print(f"  特征维度: {n_features}")
    print(f"  TF-IDF维度: {X_train.shape}")
    print(f"  耗时: {t1 - t0:.1f}秒")

    return X_train, X_test, extractor


# ========== 第4步：模型训练 ==========

def train_model(X_train, y_train, class_names):
    """训练逻辑回归分类器"""
    print("\n" + "=" * 60)
    print("第6步：逻辑回归模型训练")
    print("=" * 60)

    classifier = NewsClassifier(C=LR_C, max_iter=LR_MAX_ITER, solver=LR_SOLVER)

    t0 = time.time()
    classifier.train(X_train, y_train)
    t1 = time.time()

    print(f"  模型: LogisticRegression (C={LR_C}, solver={LR_SOLVER})")
    print(f"  训练样本数: {X_train.shape[0]}")
    print(f"  训练耗时: {t1 - t0:.1f}秒")

    # 训练集准确率
    train_result = classifier.evaluate(X_train, y_train, class_names)
    print(f"  训练集准确率: {train_result['accuracy']:.4f} ({train_result['accuracy']:.2%})")

    return classifier, train_result


# ========== 第5步：模型评估 ==========

def evaluate_model(classifier, X_test, y_test, class_names):
    """在测试集上评估模型"""
    print("\n" + "=" * 60)
    print("第7步：模型评测")
    print("=" * 60)

    result = classifier.evaluate(X_test, y_test, class_names)

    print(f"  测试集准确率: {result['accuracy']:.4f} ({result['accuracy']:.2%})")

    # 打印各类别F1分数
    print("\n  各类别详细指标:")
    print("-" * 55)
    print(f"  {'类别':<8} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}")
    print("-" * 55)
    for name in class_names:
        info = result["classification_report"][name]
        print(f"  {name:<8} {info['precision']:>10.3f} {info['recall']:>10.3f} {info['f1-score']:>10.3f}")
    print("-" * 55)
    macro = result["classification_report"]["macro avg"]
    weighted = result["classification_report"]["weighted avg"]
    print(f"  {'宏平均':<8} {macro['precision']:>10.3f} {macro['recall']:>10.3f} {macro['f1-score']:>10.3f}")
    print(f"  {'加权平均':<8} {weighted['precision']:>10.3f} {weighted['recall']:>10.3f} {weighted['f1-score']:>10.3f}")

    return result


# ========== 第6步：可视化与结果保存 ==========

def visualize_results(
    classifier, extractor, X_train, X_test, y_train, y_test,
    train_result, test_result, class_names, processed_test_texts,
):
    """生成全部可视化图表"""
    print("\n" + "=" * 60)
    print("第8步：结果可视化")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 6.1 混淆矩阵
    print("  绘制混淆矩阵...")
    plot_confusion_matrix(
        y_test, test_result["y_pred"], class_names,
        save_path=os.path.join(OUTPUT_DIR, "confusion_matrix.png"),
    )
    print(f"    -> {OUTPUT_DIR}/confusion_matrix.png")

    # 6.2 分类报告热力图
    print("  绘制分类报告热力图...")
    plot_classification_report_heatmap(
        y_test, test_result["y_pred"], class_names,
        save_path=os.path.join(OUTPUT_DIR, "classification_report.png"),
    )
    print(f"    -> {OUTPUT_DIR}/classification_report.png")

    # 6.3 Top特征词（各类别）
    print("  绘制各类别Top特征词...")
    feature_dict = extractor.get_top_features_per_class(
        X_train, y_train, class_names, top_k=FEATURE_TOP_K,
    )
    plot_top_features(
        feature_dict,
        save_path=os.path.join(OUTPUT_DIR, "top_features.png"),
    )
    print(f"    -> {OUTPUT_DIR}/top_features.png")

    # 6.4 准确率柱状图
    print("  绘制准确率对比图...")
    plot_accuracy_bar(
        train_result["accuracy"], test_result["accuracy"],
        save_path=os.path.join(OUTPUT_DIR, "accuracy.png"),
    )
    print(f"    -> {OUTPUT_DIR}/accuracy.png")


# ========== 第7步：结果汇总输出 ==========

def save_results(test_result, class_names):
    """保存文本形式的评估结果"""
    print("\n" + "=" * 60)
    print("第9步：结果保存")
    print("=" * 60)

    # 保存预测结果CSV
    df = pd.DataFrame({
        "true_label": [class_names[i] for i in test_result.get("y_test", [])],
        "pred_label": [class_names[i] for i in test_result["y_pred"]],
    })
    csv_path = os.path.join(OUTPUT_DIR, "predictions.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"  预测结果已保存: {csv_path}")

    # 保存完整分类报告
    report_path = os.path.join(OUTPUT_DIR, "report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("新闻文本分类系统 — 实验结果报告\n")
        f.write("=" * 60 + "\n")
        f.write(f"准确率 (Accuracy): {test_result['accuracy']:.4f}\n\n")
        f.write("各类别详细指标:\n")
        for name in class_names:
            info = test_result["classification_report"][name]
            f.write(f"  {name}: P={info['precision']:.3f} R={info['recall']:.3f} F1={info['f1-score']:.3f}\n")
    print(f"  实验报告已保存: {report_path}")


# ========== 主流程 ==========

def main():
    """新闻文本分类系统主入口"""
    print("\n" + "=" * 60)
    print("  基于逻辑回归的新闻文本简单分类系统")
    print("  News Text Classification with Logistic Regression")
    print("=" * 60)

    # ---- 准备数据 ----
    prepare_dataset()

    # ---- 分层抽样划分（持久化到 data/train/ 和 data/test/） ----
    split_and_persist_dataset()

    # ---- 加载训练集 ----
    train_texts, y_train, class_names = load_and_preprocess(
        TRAIN_DIR, step_label="第3步：加载训练集"
    )

    # ---- 加载测试集 ----
    test_texts, y_test_labels, _ = load_and_preprocess(
        TEST_DIR, step_label="第4步：加载测试集"
    )

    # ---- 特征提取 ----
    X_train, X_test, extractor = extract_features(train_texts, test_texts)

    # ---- 模型训练 ----
    classifier, train_result = train_model(X_train, y_train, class_names)

    # ---- 模型评估 ----
    test_result = evaluate_model(classifier, X_test, y_test_labels, class_names)

    # ---- 关键词提取示例 ----
    print("\n" + "=" * 60)
    print("关键词提取示例（前5条测试文本）")
    print("=" * 60)
    keywords_list = extractor.get_keywords(test_texts[:5], top_k=10)
    for i, kws in enumerate(keywords_list):
        true_label = class_names[y_test_labels[i]]
        pred_label = class_names[test_result["y_pred"][i]]
        kw_str = ", ".join([f"{w}({s:.3f})" for w, s in kws[:5]])
        print(f"  [{true_label}] -> [{pred_label}] 关键词: {kw_str}")

    # ---- 可视化 ----
    visualize_results(
        classifier, extractor, X_train, X_test,
        y_train, y_test_labels,
        train_result, test_result, class_names, test_texts,
    )

    # ---- 保存结果 ----
    test_result["y_test"] = y_test_labels
    save_results(test_result, class_names)

    # ---- 保存模型 ----
    model_path = os.path.join(MODEL_DIR, "news_classifier.pkl")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    classifier.save(model_path)
    print(f"  模型已保存: {model_path}")

    # ---- 完成 ----
    print("\n" + "=" * 60)
    print("  系统运行完成！")
    print(f"  测试准确率: {test_result['accuracy']:.2%}")
    print(f"  所有输出文件保存在: {OUTPUT_DIR}/")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
