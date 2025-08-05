import chromadb
from chromadb.config import Settings
import requests


class FinancialSituationMemory:
    def __init__(self, name, config=None):
        self.api_key = "sk-sdivpccxklfoaugllvmrxentsiqywqvfgoydwidepeisvmjv"
        self.api_url = "https://api.siliconflow.cn/v1/embeddings"
        self.model = "BAAI/bge-m3"

        self.chroma_client = chromadb.Client(Settings(allow_reset=True))
        self.situation_collection = self.chroma_client.create_collection(name=name)

    def get_embeddings(self, texts):
        """获取硅基流动嵌入向量"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        data = {
            "model": self.model,
            "input": texts,  # 直接传入字符串列表
            "encoding_format": "float"
        }
        response = requests.post(self.api_url, json=data, headers=headers)
        if response.status_code != 200:
            raise Exception(f"硅基流动API错误: {response.status_code} - {response.text}")
        return [item["embedding"] for item in response.json()["data"]]

    def add_situations(self, situations_and_advice):
        """添加金融场景及建议"""
        # 修复：显式转换为字符串列表
        situations = [s for s, _ in situations_and_advice]  # List[str]
        advice_list = [a for _, a in situations_and_advice]  # List[str]

        embeddings = self.get_embeddings(situations)  # 获取4个嵌入向量

        offset = self.situation_collection.count()
        ids = [str(offset + i) for i in range(len(situations))]
        metadatas = [{"recommendation": rec} for rec in advice_list]

        # 确保所有参数长度一致
        self.situation_collection.add(
            documents=situations,  # 长度4的字符串列表
            metadatas=metadatas,  # 长度4的字典列表
            embeddings=embeddings,  # 长度4的向量列表
            ids=ids  # 长度4的ID列表
        )

    def get_memories(self, current_situation, n_matches=1):
        """检索匹配建议"""
        [query_embedding] = self.get_embeddings([current_situation])

        results = self.situation_collection.query(
            query_embeddings=[query_embedding],
            n_results=n_matches,
            include=["metadatas", "documents", "distances"],
        )

        matched_results = []
        for i in range(len(results["documents"][0])):
            matched_results.append(
                {
                    "matched_situation": results["documents"][0][i],
                    "recommendation": results["metadatas"][0][i]["recommendation"],
                    "similarity_score": 1 - results["distances"][0][i],
                }
            )
        return matched_results


if __name__ == "__main__":
    matcher = FinancialSituationMemory(name='financial_memory')
    example_data = [
        ("高通胀率伴随利率上升和消费者支出下降", "考虑防御性板块如必需消费品和公用事业。审查固定收益组合久期。"),
        ("科技板块高波动性且机构抛压增加", "减少对高增长科技股的敞口。寻找现金流稳定的成熟科技公司的价值机会。"),
        ("强势美元影响新兴市场增加外汇波动", "对冲国际头寸的货币风险敞口。考虑减少新兴市场债务配置。"),
        ("市场显现板块轮动迹象且收益率上升", "重新平衡组合以维持目标配置。考虑增加受益于加息的板块敞口。"),
    ]
    matcher.add_situations(example_data)

    current_situation = "科技板块波动加剧，机构投资者减持头寸，利率上升影响成长股估值"
    try:
        recommendations = matcher.get_memories(current_situation, n_matches=2)
        for i, rec in enumerate(recommendations, 1):
            print(f"\n匹配结果 {i}:")
            print(f"相似度: {rec['similarity_score']:.2f}")
            print(f"匹配场景: {rec['matched_situation']}")
            print(f"建议: {rec['recommendation']}")
    except Exception as e:
        print(f"查询时出错: {str(e)}")