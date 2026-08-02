from __future__ import annotations

import argparse

import requests
from pymilvus import MilvusClient


MILVUS_URI = "http://127.0.0.1:19530"
COLLECTION_NAME = "rag_knowledge"

OLLAMA_URL = "http://127.0.0.1:11434"
EMBEDDING_MODEL = "qwen3-embedding:0.6b"


def embed_query(question: str) -> list[float]:
    """将用户问题转换为一个向量。"""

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
        raise RuntimeError(
            "Ollama 没有返回 Embedding"
        )

    if len(embeddings) != 1:
        raise RuntimeError(
            "单个问题应当只返回一个向量"
        )

    return embeddings[0]


def search_knowledge(
    client: MilvusClient,
    query_vector: list[float],
    top_k: int,
) -> list[dict]:
    """在 Milvus 中搜索与问题最相关的文本块。"""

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

    return results[0]


def print_results(
    question: str,
    hits: list[dict],
) -> None:
    """将原始 Milvus 搜索结果整理成人类可读形式。"""

    print()
    print("=" * 70)
    print(f"问题：{question}")
    print(f"检索结果数量：{len(hits)}")
    print("=" * 70)

    if not hits:
        print("没有检索到任何结果")
        return

    for rank, hit in enumerate(hits, start=1):
        entity = hit["entity"]
        score = hit["distance"]

        print()
        print(f"第 {rank} 名")
        print(f"相似度：{score:.6f}")
        print(f"记录 ID：{entity['id']}")
        print(f"来源：{entity['source']}")
        print(
            f"文档内块编号："
            f"{entity['chunk_index']}"
        )
        print(
            f"原文字符范围："
            f"{entity['start_char']} - "
            f"{entity['end_char']}"
        )
        print("正文：")
        print(entity["text"])
        print("-" * 70)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="使用 Milvus 检索本地知识库"
    )

    parser.add_argument(
        "question",
        help="需要查询的自然语言问题",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="返回的相关文本块数量，默认 3",
    )

    args = parser.parse_args()

    client = MilvusClient(
        uri=MILVUS_URI
    )

    existing_collections = client.list_collections()

    if COLLECTION_NAME not in existing_collections:
        raise RuntimeError(
            f"Collection 不存在：{COLLECTION_NAME}\n"
            "请先运行 09_build_rag_collection.py"
        )

    print("===== 1. 问题向量化 =====")
    print(f"问题：{args.question}")

    query_vector = embed_query(args.question)

    print(
        f"问题向量维度：{len(query_vector)}"
    )

    print()
    print("===== 2. Milvus 相似度检索 =====")

    hits = search_knowledge(
        client=client,
        query_vector=query_vector,
        top_k=args.top_k,
    )

    print_results(
        question=args.question,
        hits=hits,
    )


if __name__ == "__main__":
    main()
