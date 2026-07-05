'''
根据原问题，生成几个更具体的检索问题
'''
from langchain.prompts import PromptTemplate
import json


class QueryRewriteAgent:
    """
    Query Rewrite Agent

    功能：
    1. 接收用户问题
    2. 根据 Planner 的规划结果
    3. 生成多个检索友好的子问题

    用于提升 GraphRAG 检索召回率
    """

    def __init__(self, llm):

        self.llm = llm

        self.prompt = PromptTemplate(
            input_variables=[
                "question",
                "rewrite_num"
            ],
            template="""
你是一个检索增强问答系统中的 Query Rewrite Agent。

任务：

不要简单改写语序。

而是从不同知识角度拆解问题，
生成多个有利于知识检索的子问题。

要求：

1. 每个问题关注不同方面
2. 不允许简单同义改写
3. 不允许重复
4. 尽量覆盖：
   - 定义
   - 原理
   - 流程
   - 优势
   - 应用场景

返回格式：

{{
    "rewrite_questions":[
        "...",
        "...",
        "..."
    ]
}}

用户问题：

{question}

生成 {rewrite_num} 个检索子问题。

只返回JSON。
"""
        )

    def rewrite(
        self,
        question,
        rewrite_num=3
    ):
        """
        执行Query Rewrite

        Parameters
        ----------
        question : str
            用户原始问题

        rewrite_num : int
            需要生成几个扩展问题

        Returns
        -------
        list
            改写后的问题列表
        """

        prompt = self.prompt.format(
            question=question,
            rewrite_num=rewrite_num
        )

        response = self.llm.invoke(prompt)

        try:

            result = json.loads(
                response.content
            )

            rewrite_questions = result[
                "rewrite_questions"
            ]

            return rewrite_questions

        except Exception as e:

            print(
                "Rewrite解析失败：",
                e
            )

            return [question]