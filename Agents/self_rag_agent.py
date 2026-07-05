'''
判断答案是否充分,返回是否需要再检索，原因，以及如果需要再检索的新问题
'''
from langchain.prompts import PromptTemplate
from Models.model_utils import llm_generate


class SelfRAGAgent:

    def __init__(self, llm_model):
        self.llm_model = llm_model

    def reflect(
        self,
        question,
        answer
    ):
        """
        判断答案是否完整

        返回:
        {
            need_retrieve: bool,
            reason: str,
            new_questions: list
        }
        """

        prompt = PromptTemplate(
            template="""
你是一名答案质量评估专家。

用户问题：

{question}

当前答案：

{answer}

请判断：

1. 当前答案是否足够完整
2. 是否还需要进一步检索
3. 如果需要进一步检索，请生成1~3个新的检索问题

输出格式：

need_retrieve: True/False

reason:
原因

new_questions:
问题1
问题2
问题3
""",
            input_variables=[
                "question",
                "answer"
            ]
        )

        final_prompt = prompt.format(
            question=question,
            answer=answer
        )

        result = llm_generate(
            llm_model=self.llm_model,
            prompt=final_prompt
        )

        return self.parse_result(result)

    def parse_result(
        self,
        result
    ):
        """
        解析LLM输出
        """

        need_retrieve = False
        reason = ""
        new_questions = []

        lines = result.split("\n")

        current_section = ""

        for line in lines:

            line = line.strip()

            if not line:
                continue

            if line.lower().startswith(
                "need_retrieve"
            ):
                if "true" in line.lower():
                    need_retrieve = True

            elif line.lower().startswith(
                "reason"
            ):
                current_section = "reason"

            elif line.lower().startswith(
                "new_questions"
            ):
                current_section = "questions"

            else:

                if current_section == "reason":
                    reason += line + " "

                elif current_section == "questions":
                    new_questions.append(line)

        return {
            "need_retrieve": need_retrieve,
            "reason": reason.strip(),
            "new_questions": new_questions
        }