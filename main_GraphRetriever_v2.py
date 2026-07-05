'''
纯知识图谱查询
'''
import kuzu
from langchain.prompts import PromptTemplate
from typing import List, Dict, Tuple, Optional
from Models.LLM_Models import build_model
import networkx as nx
import matplotlib.pyplot as plt
import os
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP']
plt.rcParams['axes.unicode_minus'] = False
import json
import time

from Models.model_utils import llm_generate
from DataBase.prompt_utils import (
    build_graph_prompt,
    build_entity_prompt
)
from DataBase.config import kuzu_db_path, default_graph_config
from Prompts.prompt_graph import system_prompt

# =========================
# 实体类型过滤
# =========================

VALID_TYPES = [
    "组织",
    "人物",
    "产品",
    "公司",
    "模型",
    "技术",
    "地点"
]

class KnowledgeGraphRetriever:
    '''知识图谱检索器，用于实体关系提取、查询和回答生成（已适配 Kùzu）'''

    def __init__(self):
        """初始化知识图谱检索器，连接 Kùzu 图数据库"""
        # 连接 Kùzu 数据库（嵌入式，无需外部服务）
        self.db = kuzu.Database(kuzu_db_path)
        self.conn = kuzu.Connection(self.db)

        self.default_graph_config = default_graph_config
        self.default_system_prompt = system_prompt

    def generate_entity_relation(self, llm_model=None,
                                 input_text=None,
                                 entity_type=None,
                                 system_prompt=None,
                                 extract_parameters=None):
        """生成实体关系（与原来完全一致）"""
        if extract_parameters is None:
            extract_parameters = self.default_graph_config

        prompt = build_graph_prompt(
            input_text,
            entity_types=entity_type,
            system_prompt=system_prompt,
            extract_parameters=extract_parameters
        )

        if llm_model is None or input_text is None:
            raise ValueError('请提供有效的语言模型和输入文本！')

        response = llm_generate(llm_model=llm_model, prompt=prompt)
        return response
    
    def generate_query_entities(
        self,
        llm_model=None,
        input_text=None):
        """ 用户Query实体抽取（轻量Prompt）"""
        
        start = time.time()
        prompt = build_entity_prompt(input_text)
        prompt_time = time.time()

        response = llm_generate(
            llm_model=llm_model,
            prompt=prompt
        )
        llm_time = time.time()

        print(
            f"Prompt构造:{prompt_time-start:.2f}s"
        )
        print(
            f"LLM推理:{llm_time-prompt_time:.2f}s"
        )

        return response
    
    def parse_query_entities(self, data):

        data = data.strip()

        entities = json.loads(data)

        return entities


    def parse_from_generate_entity_relation(self, data):
        """解析实体关系字符串为实体列表和关系列表（与原来完全一致）"""
        tuple_delimiter = self.default_graph_config['tuple_delimiter']
        record_delimiter = self.default_graph_config['record_delimiter']
        completion_delimiter = self.default_graph_config['completion_delimiter']

        cleaned_data = data.rstrip(completion_delimiter)
        records = cleaned_data.split(record_delimiter)

        entities = []
        relationships = []

        for record in records:
            record = record.strip()
            if not record:
                continue

            if record.startswith(("(entity", "(relationship")):
                content = record[1:-1]
                parts = [part.strip() for part in content.split(tuple_delimiter)]

                if "entity" in record:
                    entities.append({
                        "entity_name": parts[1].strip("'\""),
                        "entity_type": parts[2].strip("'\""),
                        "entity_description": parts[3].strip("'\"")
                    })
                elif "relationship" in record:
                    relationships.append({
                        "source_entity": parts[1].strip("'\""),
                        "target_entity": parts[2].strip("'\""),
                        "relationship_description": parts[3].strip("'\""),
                        "relationship_strength": float(parts[4].strip("'\""))
                    })

        return entities, relationships

    def query_entities(self, llm_model=None,
                              input_text=None,
                              entity_type=None,
                              system_prompt=None,
                              extract_parameters=None):
        '''提取实体和关系列表（与原来完全一致）'''
        if llm_model is None or input_text is None:
            raise Exception('llm_model和input_text都必须有值，请核对！')

        data_response = self.generate_query_entities(
        llm_model=llm_model,
        input_text=input_text
    )
        print("=== entity raw response ===")
        print(data_response)
        print("response length:", len(data_response))
        print("==========================")

        entities = self.parse_query_entities(
            data_response
        )

        return entities

    def query_neo4j_by_entity(self, entity_name: str, max_depth: int = 1):
        query = """
        MATCH (a:Entity)-[r]-(b:Entity)
        WHERE a.name = $entity_name OR b.name = $entity_name

        RETURN
            a.name AS source_name,
            a.type AS source_type,
            b.name AS target_name,
            b.type AS target_type,
            r.relationship AS relationship_desc
        """

        try:
            result = self.conn.execute(
                query,
                {"entity_name": entity_name}
            )

            results = []

            while result.has_next():
                row = result.get_next()

                results.append({
                    "source_name": row[0],
                    "source_type": row[1],
                    "target_name": row[2],
                    "target_type": row[3],
                    "relationship_desc": row[4]
                })

            return results

        except Exception as e:
            print("Kuzu 查询错误:", e)
            return []        

    def generate_answer(self, llm_model, question: str, entity_name: str, kg_info: List[Dict]) -> str:
        """优化后的回答生成方法（与原来完全一致）"""
        if not kg_info:
            return f"未找到与实体「{entity_name}」相关的信息，无法回答问题。"

        kg_context = kg_info

        answer_prompt = PromptTemplate(
            template="""请根据以下知识图谱信息回答问题。
        知识图谱信息（按相关性排序）:
        {kg_context}

        问题: {question}

        回答要求:
        1. 优先使用直接关联的信息，间接关联信息仅作为补充
        2. 只回答问题明确提到的内容，不添加无关信息
        3. 若信息存在冲突，以出现次数多的描述为准
        4. 用自然语言简洁回答，避免使用技术术语
        """,
            input_variables=["kg_context", "question"]
        )

        prompt = answer_prompt.format(kg_context=kg_context, question=question)
        return llm_generate(llm_model=llm_model, prompt=prompt)

    def _extract_keywords(self, text: str) -> List[str]:
        """简单提取问题中的名词和动词作为关键词（与原来一致）"""
        import jieba
        import jieba.posseg as pseg

        allowed_pos = {'n', 'v', 'vn'}
        words = pseg.cut(text)
        return [word for word, pos in words if pos in allowed_pos]

    def _filter_kg_info(self, kg_info: List[Dict], keywords: List[str]) -> List[Dict]:
        """根据关键词过滤并排序知识图谱信息（与原来一致）"""
        if not keywords:
            return kg_info

        scored_info = []
        for item in kg_info:
            score = 0
            if 'relationship_desc' in item and item['relationship_desc']:
                for kw in keywords:
                    if kw in item['relationship_desc']:
                        score += 2
            if 'target_name' in item and item['target_name']:
                for kw in keywords:
                    if kw in item['target_name']:
                        score += 1
            scored_info.append((item, score))

        return [item for item, score in sorted(scored_info, key=lambda x: x[1], reverse=True) if score > 0]

    def retrieve_kg_context(self,llm_model,question):
        """
        KG检索统一入口
        """

        start = time.time()

        # 1. 实体抽取
        entity_start = time.time()
        entities = self.query_entities(llm_model=llm_model,input_text=question)
        valid_entities = []
        for entity in entities:
            if entity["entity_type"] in VALID_TYPES:
                valid_entities.append(entity)
        entity_time = time.time() - entity_start

        # 2. 图谱查询
        kg_start = time.time()
        kg_info = []
        for entity in valid_entities:
            info = self.query_neo4j_by_entity(entity_name=entity["entity_name"] )
            kg_info.extend(info)

        # 3. 构造上下文
        if kg_info:
            kg_context = self._build_kg_context(kg_info)
        else:
            kg_context = "未检索到知识图谱信息"
        kg_time = time.time() - kg_start

        kg_totaltime = time.time() - start

        return {
            "kg_context":kg_context, 
            "kg_totaltime":kg_totaltime, 
            "entity_time":entity_time, 
            "kg_time":kg_time
        }
    
    
    def _build_kg_context(self, kg_info):

        lines = []

        for item in kg_info:

            lines.append(
                f"{item['source_name']} "
                f"--[{item['relationship_desc']}]--> "
                f"{item['target_name']}"
            )

        return "\n".join(lines)
    
    def visualize_graph(self):
        """
        可视化整个知识图谱
        """
        query = """
        MATCH (a:Entity)-[r]->(b:Entity)
        RETURN
            a.name AS source,
            b.name AS target,
            r.relationship AS relation
        """

        result = self.conn.execute(query)

        G = nx.DiGraph()

        while result.has_next():
            row = result.get_next()

            source = row[0]
            target = row[1]
            relation = row[2]

            G.add_node(source)
            G.add_node(target)
            G.add_edge(source, target, label=relation)

        plt.figure(figsize=(18, 12))

        pos = nx.spring_layout(G, k=2.0, iterations=100, seed=42)

        nx.draw(
            G,
            pos,
            with_labels=True,
            node_size=2200,
            font_size=8,
            arrows=True
        )

        edge_labels = nx.get_edge_attributes(G, 'label')

        nx.draw_networkx_edge_labels(
            G,
            pos,
            edge_labels=edge_labels,
            font_size=8
        )

        plt.title("Knowledge Graph Visualization")
        # 创建 result 文件夹
        os.makedirs("./result", exist_ok=True)
        # 保存图片
        plt.savefig("./result/knowledge_graph.png", dpi=300, bbox_inches='tight')
        print("知识图谱图片已保存到 ./result/knowledge_graph.png")



# 使用示例
if __name__ == "__main__":
    # 1. 初始化知识图谱检索器（已自动连接 Kùzu）
    kg_retriever = KnowledgeGraphRetriever()

    # 2. 定义问题和加载LLM模型
    #query = "支付宝属于哪个公司？"
    query = "谁开发了ChatGPT？"
    llm_model = build_model(mode="ollama")

    # 3. 从问题中提取实体和关系
    entities, relationships = kg_retriever.query_entities(
        llm_model=llm_model,
        input_text=query,
        entity_type="组织、人物、产品、技术、平台、模型、公司"
    )

    # 4. 基于核心实体查询知识图谱
    kg_retriever_info = []
    for i, e in enumerate(entities):
        target_entity = e['entity_name']
        e_info = kg_retriever.query_neo4j_by_entity(
            entity_name=target_entity,
            max_depth=1
        )
        print('第{}个实体：{}，检索内容：{}'.format(i+1, target_entity, e_info))
        kg_retriever_info.append(e_info)

    # 5. 生成回答
    answer = kg_retriever.generate_answer(
        llm_model=llm_model,
        question=query,
        entity_name=target_entity,
        kg_info=kg_retriever_info
    )

    print("\n=== 生成的回答 ===")
    print(answer)
    # 6. 图谱可视化
    kg_retriever.visualize_graph()