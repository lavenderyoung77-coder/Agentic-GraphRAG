'''
封装整个流程
'''
import time
from Agents.planner_agent import PlannerAgent
from Agents.query_rewrite_agent import QueryRewriteAgent
from Agents.judge_agent import JudgeAgent
from Agents.answer_agent import AnswerAgent
from Agents.context_filter_agent import ContextFilterAgent
from Agents.self_rag_agent import SelfRAGAgent

from Models.LLM_Models import build_model

from main_GraphRagRetriever_v2 import GraphRagRetriever

# =========================
# 检索流程封装
# =========================

def retrieve_context(
    question_list,
    graphrag,
    llm
):
    entity_extract_time = 0
    kg_retrieve_time = 0
    vector_retrieve_time = 0

    all_graph_context = []
    all_vector_context = []

    for q in question_list:
        kg_result = graphrag.kg.retrieve_kg_context(llm_model=llm,question=q)
        rag_result = graphrag.retrieve_rag_context(question=q)
        all_graph_context.append(kg_result["kg_context"])
        all_vector_context.append(rag_result["rag_context"])
    
        entity_extract_time += kg_result["entity_time"]
        kg_retrieve_time += kg_result["kg_time"]
        vector_retrieve_time += rag_result["retrieve_time"]

    graph_context = "\n".join(all_graph_context)
    vector_context = "\n".join(dict.fromkeys(all_vector_context))
    

    return (
        graph_context,
        vector_context,
        entity_extract_time,
        kg_retrieve_time,
        vector_retrieve_time
    )


# =========================
# 初始化
# =========================

llm = build_model()
planner = PlannerAgent(llm)
rewriter = QueryRewriteAgent(llm)
judge = JudgeAgent(llm)
answer_agent = AnswerAgent(llm)
context_filter = ContextFilterAgent(llm)
self_rag = SelfRAGAgent(llm)
graphrag = GraphRagRetriever()

# =========================
# 用户输入
# =========================

MAX_RETRIEVE_RETRY = 2  #judge后，最多补检索次数
MAX_SELF_RAG_RETRY = 2  #selfrag后，最多反思次数

# =========================
# 主流程封装
# =========================

def ask_question(question, return_detail=False):
    
    entity_extract_time = 0
    kg_retrieve_time = 0
    vector_retrieve_time = 0
    retrieve_rounds = 0

    total_start = time.time()

    # =========================
    # Planner
    # =========================

    planner_start = time.time()
    planner_result = planner.plan(question)
    planner_time = (time.time()- planner_start)
    print(planner_result)

    # =========================
    # Rewrite
    # =========================

    rewrite_time = 0
    if planner_result["need_rewrite"]:
        rewrite_start = time.time()
        rewrite_questions = rewriter.rewrite(
            question,
            planner_result["rewrite_num"]
        )
        rewrite_time = (time.time() - rewrite_start)
        print(rewrite_questions)
    else:
        rewrite_questions = [question]


    # =========================
    # Judge-Retrieval Loop
    # =========================

    retry_count = 0
    retrieve_time = 0
    filter_time=0
    judge_time=0

    while True:
        retrieve_rounds += 1
        print("\n当前Rewrite问题：")
        for q in rewrite_questions:
            print("-", q)

        print(f"\n===== 检索轮次 {retry_count + 1} =====")

        # Retrieval
        retrieve_start = time.time()
        (   graph_context,
            raw_vector_context,
            entity_time,
            kg_time,
            vector_time
        )  = (
            retrieve_context(
                rewrite_questions,
                graphrag,
                llm
            )
        )
        entity_extract_time += entity_time
        kg_retrieve_time += kg_time
        vector_retrieve_time += vector_time
        retrieve_time += (time.time() - retrieve_start)

        # Context Filter
        filter_start = time.time()
        vector_context = (
            context_filter.filter_context(
                question,
                raw_vector_context
            )
        )
        filter_time += (time.time()- filter_start)

        #judge
        judge_start = time.time()
        judge_result = judge.judge(
            question,
            planner_result["question_type"],
            graph_context,
            vector_context
        )
        judge_time += (time.time()- judge_start)
        print(judge_result)

        if judge_result["sufficient"]:
            print("\nJudge认为证据充分\n")
            break

        retry_count += 1

        if retry_count >= MAX_RETRIEVE_RETRY:
            print("\n达到最大检索次数\n")
            break

        print("\nJudge认为证据不足，开始补充检索...\n")

        if planner_result["need_rewrite"]:

            rewrite_questions.extend(
                rewriter.rewrite(
                    question,
                    2
                )
            )

        else:
            print("List题跳过Rewrite，直接扩大检索")
        



    # =========================
    # Answer
    # =========================

    answer_start = time.time()
    answer = answer_agent.generate_answer(
        question,
        graph_context,
        vector_context
    )
    answer_time = (time.time()- answer_start)
    print("\n完整答案：\n")
    print(answer)

    # =========================
    # Self-RAG Loop
    # =========================

    self_retry = 0
    self_rag_time = 0
    self_rag_rounds = 0

    while True:
        self_rag_rounds += 1

        self_rag_start = time.time()

        reflection = self_rag.reflect(
            question,
            answer
        )
        self_rag_time += (time.time()- self_rag_start)
        print("\nSelf-RAG结果：")
        print(reflection)

        # 满意则结束
        if not reflection["need_retrieve"]:

            print("\nSelf-RAG认为答案充分\n")
            break

        self_retry += 1

        if self_retry >= MAX_SELF_RAG_RETRY:

            print("\n达到最大Self-RAG次数\n")
            break

        print(
            f"\nSelf-RAG触发补检索（第{self_retry}次）\n"
        )
        retrieve_rounds += 1

        # 新问题
        new_questions = [
        q for q in reflection["new_questions"]
        if "无需" not in q
    ]

        for q in new_questions:
            print("-", q)

        retrieve_start = time.time()
        # 再检索
        (
            new_graph_context,
            new_vector_context,
            entity_time,
            kg_time,
            vector_time
        ) = retrieve_context(
            new_questions,
            graphrag,
            llm
        )
        entity_extract_time += entity_time
        kg_retrieve_time += kg_time
        vector_retrieve_time += vector_time
        retrieve_time += (time.time() - retrieve_start)

        filter_start = time.time()
        # Context Filter
        new_vector_context = (
            context_filter.filter_context(
                question,
                new_vector_context
            )
        )
        filter_time += (time.time() - filter_start)

        # 合并上下文
        graph_context += "\n" + new_graph_context

        vector_context += "\n" + new_vector_context

        # 重新生成答案
        answer = answer_agent.generate_answer(
            question,
            graph_context,
            vector_context
        )
        
        print("\n更新后的答案：\n")
        print(answer)

    print("\n===================")
    print("最终答案")
    print("===================\n")

    print(answer)

    total_time = (time.time()- total_start)

    if not return_detail:
        return answer

    return {
        "answer": answer,
        "planner_time": round(planner_time,2),
        "rewrite_time": round(rewrite_time,2),
        "retrieve_time": round(retrieve_time,2),
        "filter_time": round(filter_time,2),
        "judge_time": round(judge_time,2),
        "answer_time": round(answer_time,2),
        "self_rag_time": round(self_rag_time,2),
        "total_time": round(total_time,2),
        "entity_extract_time":round(entity_extract_time,2),
        "kg_retrieve_time": round(kg_retrieve_time,2),
        "vector_retrieve_time":round(vector_retrieve_time,2),
        "retrieve_rounds":retrieve_rounds,
        "self_rag_rounds":self_rag_rounds,
    }

if __name__ == "__main__":

    question = input("请输入问题：")

    ask_question(question)