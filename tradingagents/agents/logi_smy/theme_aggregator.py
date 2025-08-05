import os
import json
import time
import requests
import uuid
import numpy as np
import chromadb
from chromadb.config import Settings
from sklearn.cluster import MiniBatchKMeans
from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import logging
import glob


# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ChromaThemeKnowledgeBase:
    """基于Chromadb的主题知识库管理系统"""

    def __init__(self, embedding_api_url="https://api.siliconflow.cn/v1/embeddings", embedding_model="BAAI/bge-m3"):
        # 嵌入服务配置
        self.api_url = embedding_api_url
        self.embedding_model = embedding_model
        self.api_key = "sk-sdivpccxklfoaugllvmrxentsiqywqvfgoydwidepeisvmjv"

        # Chromadb客户端初始化
        self.client = chromadb.Client(Settings(allow_reset=True))

        # 创建/加载主题集合
        self.collection = self.client.create_collection(
            name="stock_themes",
            metadata={"hnsw:space": "cosine"}
        )

    def get_embeddings(self, texts):
        """从硅基流动API获取嵌入向量"""
        if not texts:
            return []

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        data = {
            "model": self.embedding_model,
            "input": texts,
            "encoding_format": "float"
        }

        try:
            response = requests.post(self.api_url, json=data, headers=headers, timeout=15)
            response.raise_for_status()
            return [item["embedding"] for item in response.json()["data"]]
        except Exception as e:
            logger.error(f"嵌入API请求失败: {str(e)}")
            raise ConnectionError(f"嵌入API请求失败: {str(e)}")

    def add_theme(self, theme_text, theme_id=None):
        """添加主题到知识库"""
        if not theme_text:
            return None

        # 生成唯一ID如果未提供
        if not theme_id:
            theme_id = f"theme_{uuid.uuid4().hex[:12]}"

        # 获取主题嵌入
        embeddings = self.get_embeddings([theme_text])
        if not embeddings:
            return None

        # 检查是否已存在相似主题
        existing = self.search_themes(theme_text, k=1, threshold=0.9)
        if existing and existing[0]["score"] >= 0.95:
            return existing[0]["id"]  # 返回已存在主题ID

        # 添加到Chromadb集合
        self.collection.add(
            ids=[theme_id],
            documents=[theme_text],
            embeddings=embeddings,
            metadatas=[{"model": self.embedding_model}]
        )
        return theme_id

    def search_themes(self, query_text, k=5, threshold=0.7):
        """搜索相似主题"""
        if not query_text:
            return []

        query_emb = self.get_embeddings([query_text])
        if not query_emb:
            return []

        results = self.collection.query(
            query_embeddings=query_emb,
            n_results=k,
            include=["documents", "distances", "metadatas"]
        )

        # 处理查询结果
        matched_themes = []
        for i in range(len(results["ids"][0])):
            theme_id = results["ids"][0][i]
            theme_text = results["documents"][0][i]
            distance = results["distances"][0][i]
            similarity = 1.0 - distance  # Chromadb使用距离而非相似度

            if similarity >= threshold:
                matched_themes.append({
                    "id": theme_id,
                    "text": theme_text,
                    "score": similarity
                })

        # 按相似度排序返回
        return sorted(matched_themes, key=lambda x: x["score"], reverse=True)

    def cluster_themes(self, max_clusters=500):
        """聚类相似主题"""
        # 获取所有主题的嵌入
        all_items = self.collection.get(include=["embeddings", "documents"])
        embeddings = np.array(all_items["embeddings"])
        themes = all_items["documents"]

        if len(themes) <= 1:
            return themes

        # 自动确定聚类数量
        min_clusters = max(2, int(len(themes) * 0.05))
        n_clusters = min(max_clusters, min_clusters)

        # 聚类分析
        clusterer = MiniBatchKMeans(
            n_clusters=n_clusters,
            batch_size=min(500, len(themes))
        )
        clusterer.fit(embeddings)

        # 选择距离簇中心最近的主题作为代表
        representative_themes = []
        for cluster_id in np.unique(clusterer.labels_):
            indices = np.where(clusterer.labels_ == cluster_id)[0]
            centroid = clusterer.cluster_centers_[cluster_id]

            # 寻找最近的主题
            cluster_embeddings = embeddings[indices]
            distances = np.linalg.norm(cluster_embeddings - centroid, axis=1)
            closest_idx = indices[np.argmin(distances)]
            representative_themes.append(themes[closest_idx])

        return representative_themes


class StockData:
    __slots__ = ('stock_code', 'company', 'indiv_logi', 'themes')

    def __init__(self, stock_code, company, indiv_logi):
        self.stock_code = stock_code
        self.company = company
        self.indiv_logi = indiv_logi
        self.themes = []


class ThemeAnalyzer:
    """基于知识库的主题分析系统"""

    def __init__(self, llm, kb_path="./chroma_db"):
        self.llm = llm
        self.knowledge_base = ChromaThemeKnowledgeBase(chroma_persist_path=kb_path)
        self.lock = threading.Lock()  # 线程安全锁

        # 统计数据
        self.theme_generation_count = 0
        self.theme_match_count = 0

    def generate_new_themes(self, logics_batch):
        """使用大模型批量生成新主题"""
        system_message = SystemMessage(content=(
            "您是一位专业的A股主题分析师，请将以下股票投资逻辑归纳为1-5个投资主题(每个主题≤20字)。\n"
            "要求：\n"
            "- 主题体现核心驱动因素(政策/技术/资金等)\n"
            "- 主题名称简洁明确(如'AI算力基建'而非'人工智能相关')\n"
            "- 输出格式：纯文本，主题间用英文逗号分隔\n\n"
            "当前股票组逻辑：\n"
            f"{logics_batch}"
        ))
        prompt = ChatPromptTemplate.from_messages([system_message, ])

        chain = prompt | self.llm
        result = chain.invoke({})

        # 解析响应内容
        content = result.content
        logger.info(f"生成新主题: {content}")
        new_themes = [theme.strip() for theme in content.split(",") if theme.strip()]

        # 添加到知识库
        theme_ids = []
        for theme in new_themes:
            theme_id = self.knowledge_base.add_theme(theme)
            if theme_id:
                theme_ids.append(theme_id)
                with self.lock:
                    self.theme_generation_count += 1

        return new_themes

    def match_stock_to_themes(self, stock, similarity_threshold=0.75):
        """匹配股票逻辑到主题"""
        try:
            # 优先使用知识库匹配
            matched_themes = self.knowledge_base.search_themes(
                stock.indiv_logi,
                k=3,
                threshold=similarity_threshold
            )

            if matched_themes:
                stock.themes = [theme["text"] for theme in matched_themes]
                with self.lock:
                    self.theme_match_count += 1
                return True

            # 无匹配则生成新主题
            new_themes = self.generate_new_themes([stock.indiv_logi])
            if new_themes:
                stock.themes = new_themes
                return True
        except Exception as e:
            logger.error(f"股票 {stock.stock_code} 主题匹配错误: {str(e)}")

        return False

    def load_stock_data(self, json_dir):
        """从JSON目录加载股票数据"""
        stocks = []
        # for filename in os.listdir(json_dir):
        #     if not filename.endswith('.json'):
        #         continue
        #
        #     filepath = os.path.join(json_dir, filename)
        for filepath in glob.glob(f"{json_dir}/**/*.json", recursive=True):
            try:
                with open(filepath, 'r') as f:
                    data = json.load(f)
                    data_date = str(filepath).split('/')[-1].split('.')[0].split('_')[-1]
                    data = data.get(data_date)
                    stocks.append(StockData(
                        data.get("stock_code", ""),
                        data.get("company_of_interest", ""),
                        data.get("indiv_logi", "")
                    ))
            except Exception as e:
                logger.error(f"加载文件 {filepath} 失败: {str(e)}")

        return stocks

    def save_results(self, stocks, json_dir):
        """保存结果到文件"""
        success_count = 0
        for stock in stocks:
            filepath = os.path.join(json_dir, f"{stock.stock_code}.json")
            try:
                # 读取-更新-写回
                with open(filepath, 'r+') as f:
                    data = json.load(f)
                    data["themes"] = stock.themes
                    f.seek(0)
                    json.dump(data, f, ensure_ascii=False, indent=2)
                    f.truncate()
                success_count += 1
            except Exception as e:
                logger.error(f"保存股票 {stock.stock_code} 失败: {str(e)}")

        return success_count

    def process_stocks(self, json_dir, concurrency=10):
        """处理所有股票数据的主流程（多线程版）"""
        logger.info(f"开始处理目录: {json_dir}")

        # 加载股票数据
        stocks = self.load_stock_data(json_dir)
        if not stocks:
            logger.warning("未找到有效的股票数据文件")
            return

        total_stocks = len(stocks)
        logger.info(f"成功加载 {total_stocks} 只个股数据")

        # 多线程主题匹配
        logger.info("开始主题匹配（多线程）...")
        start_time = time.time()

        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            # 提交所有任务
            future_to_stock = {
                executor.submit(self.match_stock_to_themes, stock): stock
                for stock in stocks
            }

            # 等待所有任务完成
            for future in as_completed(future_to_stock):
                stock = future_to_stock[future]
                try:
                    future.result()  # 获取结果（如有异常会在此处抛出）
                except Exception as e:
                    logger.error(f"处理股票 {stock.stock_code} 出错: {str(e)}")

        duration = time.time() - start_time
        logger.info(f"主题匹配完成，耗时: {duration:.2f}秒")

        # 聚类生成全局主题池
        logger.info("开始主题聚类...")
        global_themes = self.knowledge_base.cluster_themes()
        logger.info(f"生成全局主题池: {len(global_themes)}个主题: {global_themes}")

        # 保存结果
        logger.info("保存结果...")
        success_count = self.save_results(stocks, json_dir)

        # 输出统计
        logger.info(f"\n处理完成! 成功处理: {success_count}/{total_stocks}")
        logger.info(f"API调用统计: 主题生成 {self.theme_generation_count} 次, 主题匹配 {self.theme_match_count} 次")


# 主执行流程
if __name__ == "__main__":

    # 初始化模型（需要根据实际情况实现）
    llm = ChatDeepSeek(
        model= "deepseek-chat",
        base_url= "https://api.deepseek.com/v1",
        api_key = "sk-d867705f8bd646f286cf2fd387415e8b"
    )

    analyzer = ThemeAnalyzer(llm, kb_path="/Users/yaozhimin/Documents/Code/TradingAgents_CN/data_cache/chroma_db_stock_themes")

    # 配置参数
    DATA_DIR = "/Users/yaozhimin/Documents/Code/TradingAgents_CN/eval_results"
    CONCURRENCY_LEVEL = 5  # 根据API限制合理设置

    analyzer.process_stocks(
        json_dir=DATA_DIR,
        concurrency=CONCURRENCY_LEVEL
    )