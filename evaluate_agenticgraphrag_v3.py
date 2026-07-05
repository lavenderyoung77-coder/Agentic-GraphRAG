"""
作用：
评测 Agentic GraphRAG 在 benchmark.json 上的表现

is_correct函数修正

作者：
Young + ChatGPT
"""

import json
import time
from tqdm import tqdm

# 导入AgenticGraphRAG系统
from main_AgenticGraphRAG_v8 import ask_question
from Models.LLM_Models import build_model

# ===================================
# 加载Benchmark
# ===================================

def load_benchmark(path="./benchmark/benchmark_v4.json"):

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as f:

        benchmark = json.load(f)

    return benchmark


# ===================================
# 判断答案是否正确
# ===================================

def is_correct(prediction, ground_truth):

    if not prediction:
        return False

    if not ground_truth:
        return False

    keywords = (
        ground_truth
        .replace("，", "、")
        .replace(",", "、")
        .split("、")
    )

    keywords = [
        kw.strip()
        for kw in keywords
        if kw.strip()
    ]

    if len(keywords) == 0:
        return False

    hit_count = 0

    for kw in keywords:

        if kw.lower() in prediction.lower():
            hit_count += 1

    # 单关键词
    if len(keywords) == 1:
        return hit_count == 1

    # 多关键词覆盖率

    coverage = hit_count / len(keywords)

    return coverage >= 0.6

# ===================================
# 主评测函数
# ===================================

def evaluate():

    evaluate_start = time.time()
    benchmark = load_benchmark()
    total = len(benchmark)
    correct = 0
    results = []

    print(
        f"\n开始评测，共 {total} 题...\n"
    )

    for idx, sample in enumerate(tqdm(benchmark), start=1):

        question = sample["question"]
        gt = sample["answer"]
        start_time = time.time()

        try:
            result = ask_question(
                question,
                return_detail=True
            )
            prediction = result["answer"]

        except Exception as e:

            prediction = f"ERROR: {str(e)}"

            result = {
                "planner_time":0,
                "rewrite_time":0,
                "retrieve_time":0,
                "entity_extract_time":0,
                "kg_retrieve_time":0,
                "vector_retrieve_time":0,
                "filter_time":0,
                "judge_time":0,
                "answer_time":0,
                "self_rag_time":0,
                "retrieve_rounds":0,
                "self_rag_rounds":0,
                "total_time":0
            }
        
        end_time = time.time()
        cost_time = end_time - start_time

        hit = is_correct(
            prediction,
            gt
        )

        if hit:
            correct += 1

        current_acc = correct / idx

        results.append(
            {
                "question": question,
                "ground_truth": gt,
                "prediction": prediction,
                "correct": hit,
                "time": round(cost_time, 2),
                "planner_time":result["planner_time"],
                "rewrite_time":result["rewrite_time"],
                "retrieve_time":result["retrieve_time"],
                "entity_extract_time":result["entity_extract_time"],
                "kg_retrieve_time":result["kg_retrieve_time"],
                "vector_retrieve_time":result["vector_retrieve_time"],
                "filter_time":result["filter_time"],
                "judge_time":result["judge_time"],
                "answer_time":result["answer_time"],
                "self_rag_time":result["self_rag_time"],
                "retrieve_rounds":result["retrieve_rounds"],
                "self_rag_rounds":result["self_rag_rounds"],
                "total_time":result["total_time"]
            }
        )

        print("\n" + "="*60)
        print(f"题目 {idx}/{total}")
        print("问题:", question)
        print("标准答案:", gt)
        print("模型答案:", prediction)
        print("本题是否正确:", hit)
        print( f"累计正确数: {correct}/{idx}")
        print(f"当前准确率: {current_acc:.2%}")
        print(f"本题耗时: {cost_time:.2f}s")
        print("planner_time:", result["planner_time"])
        print("rewrite_time:", result["rewrite_time"])
        print("retrieve_time:", result["retrieve_time"])
        print("entity_extract_time:", result["entity_extract_time"])
        print("kg_retrieve_time:", result["kg_retrieve_time"])
        print("vector_retrieve_time:", result["vector_retrieve_time"])
        print("filter_time:", result["filter_time"])
        print("judge_time:", result["judge_time"])
        print("answer_time:", result["answer_time"])
        print("self_rag_time:", result["self_rag_time"])
        print("retrieve_rounds:", result["retrieve_rounds"])
        print("self_rag_rounds:", result["self_rag_rounds"])
        print("total_time:", result["total_time"])
        print("")
        print("="*60)

    accuracy = correct / total

    avg_time = (
        sum(
            item["time"]
            for item in results
        )
        / total
    )

    avg_planner = sum(x["planner_time"] for x in results) / total
    avg_rewrite = sum(x["rewrite_time"] for x in results) / total
    avg_retrieve = sum(x["retrieve_time"] for x in results) / total
    avg_entity_extract = sum(x["entity_extract_time"] for x in results) / total
    avg_kg_retrieve = sum(x["kg_retrieve_time"] for x in results) / total
    avg_vector_retrieve = sum(x["vector_retrieve_time"] for x in results) / total
    avg_filter = sum(x["filter_time"] for x in results) / total
    avg_judge = sum(x["judge_time"] for x in results) / total
    avg_answer = sum(x["answer_time"] for x in results) / total
    avg_self_rag = sum(x["self_rag_time"] for x in results) / total
    avg_retrieve_rounds = sum(x["retrieve_rounds"] for x in results) / total
    avg_self_rag_rounds = sum(x["self_rag_rounds"] for x in results) / total
    avg_total = sum(x["total_time"] for x in results) / total

    print("\n====================")
    print("评测完成")
    print("====================")

    print(f"总题数: {total}")
    print(f"正确数: {correct}")
    print(f"准确率: {accuracy:.2%}")
    print(f"平均耗时: {avg_time:.2f}s")
    print(f"avg_planner: {avg_planner:.2f}")
    print(f"avg_rewrite: {avg_rewrite:.2f}")
    print(f"avg_retrieve: {avg_retrieve:.2f}")
    print(f"avg_entity_extract: {avg_entity_extract:.2f}")
    print(f"avg_kg_retrieve: {avg_kg_retrieve:.2f}")
    print(f"avg_vector_retrieve: {avg_vector_retrieve:.2f}")
    print(f"avg_filter: {avg_filter:.2f}")
    print(f"avg_judge: {avg_judge:.2f}")
    print(f"avg_answer: {avg_answer:.2f}")
    print(f"avg_self_rag: {avg_self_rag:.2f}")
    print(f"avg_retrieve_rounds: {avg_retrieve_rounds:.2f}")
    print(f"avg_self_rag_rounds: {avg_self_rag_rounds:.2f}")
    print(f"avg_total: {avg_total:.2f}")

    # 保存结果

    with open(
        "./eval_AgenticGraphRag_result_v4.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            results,
            f,
            ensure_ascii=False,
            indent=2
        )

    print(
        "\n详细结果已保存到："
        "eval_AgenticGraphRag_result_v4.json"
    )

    evaluate_end = time.time()

    total_time = (
        evaluate_end
        - evaluate_start
    )


    print(
    f"总评测耗时: "
    f"{total_time:.2f}s"
    )


# ===================================
# 启动
# ===================================

if __name__ == "__main__":

    evaluate()