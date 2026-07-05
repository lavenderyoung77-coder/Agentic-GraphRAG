'''
判断检索结果是否充分,并说明理由

'''
from langchain.prompts import PromptTemplate

import json


class JudgeAgent:
    """
    Evidence Judge Agent

    功能：

    1. 判断检索结果是否足够回答问题

    2. 判断是否需要重新检索

    3. 为后续 Self-RAG / CRAG 提供基础

    输入：

    question
    graph_context
    vector_context

    输出：

    {
        "sufficient": true,
        "reason": "..."
    }
    """

    def __init__(self, llm):

        self.llm = llm

        self.prompt = PromptTemplate(
            input_variables=[
                "question",
                "question_type",
                "graph_context",
                "vector_context"
            ],

            template="""
你是一个 GraphRAG 系统中的 Evidence Judge Agent。

任务：

根据用户问题和检索结果，

判断当前证据是否足够回答问题。

评估标准：

1. 是否存在与问题直接相关的信息

2. 是否包含关键实体

3. 是否能够支撑完整回答

4. 是否存在明显缺失


返回格式：

{{
    "sufficient": true,
    "reason": "原因说明"
}}

或

{{
    "sufficient": false,
    "reason": "缺失内容说明"
}}



对于不同问题类型：

1. fact
单个事实能够被证据直接支持即可。

2. comparison
比较双方的信息都必须出现。

3. summary
必须覆盖主要方面。
如果只覆盖部分内容，应返回 false。

4. list
必须特别严格判断。

当问题包含：
"哪些"
"有哪些"
"列举"
"包括哪些"

等枚举型表达时：

不要因为出现几个相关实体就认为证据充分。

只有当检索结果已经覆盖大部分候选实体，
且基本不存在明显遗漏时，
才能返回 sufficient=true。

如果当前证据只包含少量实体，
或者仍有较大概率遗漏实体，
必须返回：

{{
    "sufficient": false,
    "reason": "枚举结果可能不完整"
}}

对于 list 类型问题：

宁可多检索一次，
也不要过早返回 sufficient=true。



====================

用户问题：

{question}

====================

问题类型：

{question_type}

====================

知识图谱检索结果：

{graph_context}

====================

向量检索结果：

{vector_context}

====================

只返回JSON。
"""
        )

    def judge(
        self,
        question,
        question_type,
        graph_context,
        vector_context
    ):
        """
        判断证据是否充分

        Parameters
        ----------
        question : str

        graph_context : str

        vector_context : str

        Returns
        -------
        dict

        {
            "sufficient": bool,
            "reason": str
        }
        """

        prompt = self.prompt.format(
            question=question,
            question_type=question_type,
            graph_context=graph_context,
            vector_context=vector_context
        )

        response = self.llm.invoke(prompt)

        try:

            result = json.loads(
                response.content
            )

            return result

        except Exception as e:

            print(
                "Judge解析失败：",
                e
            )

            return {
                "sufficient": False,
                "reason": "Judge解析失败,重新检索一次"
            }