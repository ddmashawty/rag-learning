import math
from pprint import pprint

import requests


OLLAMA_URL = "http://127.0.0.1:11434"
EMBEDDING_MODEL = "qwen3-embedding:0.6b"


def embed_texts(texts: list[str]) -> list[list[float]]:
    response = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={
            "model": EMBEDDING_MODEL,
            "input": texts,
            "truncate": False,
        },
        timeout=300,
    )

    response.raise_for_status()

    response_data = response.json()
    embeddings = response_data["embeddings"]

    if len(embeddings) != len(texts):
        raise RuntimeError(
            "返回的向量数量与输入文本数量不一致"
        )

    return embeddings


def cosine_similarity(
    vector_a: list[float],
    vector_b: list[float],
) -> float:
    if len(vector_a) != len(vector_b):
        raise ValueError("两个向量的维度必须相同")

    dot_product = sum(
        value_a * value_b
        for value_a, value_b in zip(vector_a, vector_b)
    )

    norm_a = math.sqrt(
        sum(value * value for value in vector_a)
    )

    norm_b = math.sqrt(
        sum(value * value for value in vector_b)
    )

    if norm_a == 0 or norm_b == 0:
        raise ValueError("不能计算零向量的余弦相似度")

    return dot_product / (norm_a * norm_b)


def main() -> None:
    texts = [
        "Milvus 是一个用于向量存储和相似度检索的数据库。",
        "向量数据库可以保存 Embedding 并查找语义相似的内容。",
        "今天下午天气很好，我准备去公园散步。",
    ]

    embeddings = embed_texts(texts)

    print(f"输入文本数量：{len(texts)}")
    print(f"返回向量数量：{len(embeddings)}")
    print(f"每个向量的维度：{len(embeddings[0])}")

    print("\n第一个向量的前 10 个数值：")
    pprint(embeddings[0][:10])

    similarity_0_1 = cosine_similarity(
        embeddings[0],
        embeddings[1],
    )

    similarity_0_2 = cosine_similarity(
        embeddings[0],
        embeddings[2],
    )

    print("\n文本内容：")

    for index, text in enumerate(texts):
        print(f"{index}: {text}")

    print("\n余弦相似度：")
    print(
        "文本 0 与文本 1："
        f"{similarity_0_1:.6f}"
    )
    print(
        "文本 0 与文本 2："
        f"{similarity_0_2:.6f}"
    )

    if similarity_0_1 > similarity_0_2:
        print("\n验证通过：语义相关文本的相似度更高")
    else:
        print("\n结果不符合预期，需要进一步检查")


if __name__ == "__main__":
    main()
