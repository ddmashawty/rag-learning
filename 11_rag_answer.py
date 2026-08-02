from __future__ import annotations

import argparse
from typing import Any

import requests
from pymilvus import MilvusClient


MILVUS_URI = "http://127.0.0.1:19530"
COLLECTION_NAME = "rag_knowledge"

OLLAMA_URL = "http://127.0.0.1:11434"
EMBEDDING_MODEL = "qwen3-embedding:0.6b"
CHAT_MODEL = "qwen3:4b-instruct"


SYSTEM_PROMPT = """
你是一个本地知识库问答助手。

必须遵守以下规则：

1. 只能依据用户提供的“检索资料”回答。
2. 不得使用检索资料之外的常识、记忆或猜测补充答案。
3. 如果资料不足以回答问题，只回答：
   根据当前知识库无法确定。
4. 回答中的事实必须标注对应资料编号，例如：[资料1]。
5. 不得编造资料编号、文件名、数字或结论。
6. 回答应简洁、直接。
""".strip()


def embed_query(question: str) -> list[float]:
    """使用 Ollama Embedding 模型生成问题向量。"""

    question = question.strip()

    if not question:
        raise ValueError("问题不能为空")

    response = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={
            "model": EMBEDDING_MODEL,
            "input": question,
            "truncate": False,
        },
        timeout=300,
    )

    response.raise_for_status()

    response_data = response.json()
    embeddings = response_data.get("embeddings")

    if not embeddings:
        raise RuntimeError("Ollama 没有返回问题向量")

    if len(embeddings) != 1:
        raise RuntimeError(
            "单个问题应该只返回一个向量"
        )

    return embeddings[0]


def search_knowledge(
    client: MilvusClient,
    query_vector: list[float],
    top_k: int,
) -> list[dict[str, Any]]:
    """在 Milvus 中搜索相关文本块。"""

    if top_k <= 0:
        raise ValueError("top_k 必须大于 0")

    results = client.search(
        collection_name=COLLECTION_NAME,
        data=[query_vector],
        anns_field="vector",
        limit=top_k,
        search_params={
            "metric_type": "COSINE",
            "params": {},
        },
        output_fields=[
            "id",
            "text",
            "source",
            "chunk_index",
            "start_char",
            "end_char",
        ],
    )

    if not results:
        return []

    return list(results[0])


def format_context(
    hits: list[dict[str, Any]],
) -> str:
    """把 Milvus 检索结果转换为 Prompt 上下文。"""

    context_blocks: list[str] = []

    for index, hit in enumerate(hits, start=1):
        entity = hit["entity"]

        block = (
            f"[资料{index}]\n"
            f"来源文件：{entity['source']}\n"
            f"文本块编号：{entity['chunk_index']}\n"
            f"相似度：{hit['distance']:.6f}\n"
            f"正文：\n{entity['text']}"
        )

        context_blocks.append(block)

    return "\n\n".join(context_blocks)


def generate_answer(
    question: str,
    context: str,
) -> dict[str, Any]:
    """调用本地对话模型，根据检索资料回答。"""

    user_prompt = f"""
以下是从本地知识库检索到的资料：

{context}

用户问题：
{question}

请严格依据资料回答，并按要求标注资料编号。
""".strip()

    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": CHAT_MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            "think": False,
            "stream": False,
        },
        timeout=600,
    )

    response.raise_for_status()

    response_data = response.json()
    message = response_data.get("message", {})
    answer = message.get("content", "").strip()

    if not answer:
        raise RuntimeError("对话模型没有返回答案")

    return {
        "answer": answer,
        "model": response_data.get("model"),
        "prompt_eval_count": response_data.get(
            "prompt_eval_count"
        ),
        "eval_count": response_data.get(
            "eval_count"
        ),
    }


def print_retrieval_results(
    hits: list[dict[str, Any]],
) -> None:
    """打印检索到的来源和相似度。"""

    print()
    print("===== 检索结果 =====")

    for rank, hit in enumerate(hits, start=1):
        entity = hit["entity"]
        preview = entity["text"][:100].replace(
            "\n",
            " ",
        )

        print()
        print(f"第 {rank} 名")
        print(
            f"相似度：{hit['distance']:.6f}"
        )
        print(f"来源：{entity['source']}")
        print(
            f"chunk_index："
            f"{entity['chunk_index']}"
        )
        print(f"正文预览：{preview}...")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="纯 Python + Milvus + Ollama RAG 问答"
    )

    parser.add_argument(
        "question",
        help="需要向知识库提出的问题",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="检索文本块数量，默认 3",
    )

    parser.add_argument(
        "--show-context",
        action="store_true",
        help="显示发送给大语言模型的完整上下文",
    )

    args = parser.parse_args()

    print("===== 1. 检查知识库 =====")

    client = MilvusClient(uri=MILVUS_URI)

    if COLLECTION_NAME not in client.list_collections():
        raise RuntimeError(
            f"Collection 不存在：{COLLECTION_NAME}\n"
            "请先运行 09_build_rag_collection.py"
        )

    print(f"Collection：{COLLECTION_NAME}")

    print()
    print("===== 2. 问题向量化 =====")
    print(f"问题：{args.question}")

    query_vector = embed_query(args.question)

    print(
        f"问题向量维度：{len(query_vector)}"
    )

    print()
    print("===== 3. Milvus 检索 =====")

    hits = search_knowledge(
        client=client,
        query_vector=query_vector,
        top_k=args.top_k,
    )

    if not hits:
        print("没有检索到任何资料")
        print("根据当前知识库无法确定。")
        return

    print_retrieval_results(hits)

    print()
    print("===== 4. 组装上下文 =====")

    context = format_context(hits)

    print(
        f"上下文字符数：{len(context)}"
    )

    if args.show_context:
        print()
        print("----- 完整上下文 -----")
        print(context)
        print("----- 上下文结束 -----")

    print()
    print("===== 5. 本地模型生成答案 =====")

    result = generate_answer(
        question=args.question,
        context=context,
    )

    print()
    print("回答：")
    print(result["answer"])

    print()
    print("模型运行信息：")
    print(f"模型：{result['model']}")
    print(
        f"输入 token 数："
        f"{result['prompt_eval_count']}"
    )
    print(
        f"输出 token 数："
        f"{result['eval_count']}"
    )


if __name__ == "__main__":
    main()
