from __future__ import annotations

import argparse
from pathlib import Path

import requests
from pymilvus import DataType, MilvusClient


PROJECT_ROOT = Path(__file__).resolve().parent
KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge"

SUPPORTED_SUFFIXES = {".md", ".txt"}

MILVUS_URI = "http://127.0.0.1:19530"
COLLECTION_NAME = "rag_knowledge"

OLLAMA_URL = "http://127.0.0.1:11434"
EMBEDDING_MODEL = "qwen3-embedding:0.6b"

CHUNK_SIZE = 180
CHUNK_OVERLAP = 40
EMBEDDING_BATCH_SIZE = 16


def load_documents(
    directory: Path,
) -> list[dict[str, str]]:
    """读取 knowledge 目录下的 Markdown 和 TXT 文件。"""

    documents: list[dict[str, str]] = []

    for file_path in sorted(directory.rglob("*")):
        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue

        text = file_path.read_text(
            encoding="utf-8",
            errors="replace",
        ).strip()

        if not text:
            print(f"跳过空文件：{file_path}")
            continue

        relative_path = file_path.relative_to(PROJECT_ROOT)

        documents.append(
            {
                "text": text,
                "source": relative_path.as_posix(),
            }
        )

    return documents


def split_text(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[dict[str, int | str]]:
    """按照固定字符长度切分一段文本。"""

    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap 不能小于 0")

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap 必须小于 chunk_size"
        )

    chunks: list[dict[str, int | str]] = []

    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)

        chunk_text = text[start:end].strip()

        if chunk_text:
            chunks.append(
                {
                    "text": chunk_text,
                    "start_char": start,
                    "end_char": end,
                }
            )

        if end >= text_length:
            break

        start = end - chunk_overlap

    return chunks


def split_documents(
    documents: list[dict[str, str]],
) -> list[dict[str, int | str]]:
    """将多份文档转换为一个统一的 chunk 列表。"""

    all_chunks: list[dict[str, int | str]] = []

    for document in documents:
        document_chunks = split_text(
            text=document["text"],
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )

        for chunk_index, chunk in enumerate(
            document_chunks
        ):
            all_chunks.append(
                {
                    "text": chunk["text"],
                    "source": document["source"],
                    "chunk_index": chunk_index,
                    "start_char": chunk["start_char"],
                    "end_char": chunk["end_char"],
                }
            )

    return all_chunks


def batched(
    items: list[str],
    batch_size: int,
) -> list[list[str]]:
    """将文本列表分成多个小批次。"""

    batches: list[list[str]] = []

    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        batches.append(batch)

    return batches


def embed_texts(
    texts: list[str],
) -> list[list[float]]:
    """调用 Ollama，将多段文本转换为向量。"""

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
            "Embedding 数量与输入文本数量不一致"
        )

    return embeddings


def embed_all_chunks(
    chunks: list[dict[str, int | str]],
) -> list[list[float]]:
    """分批为所有 chunk 生成向量。"""

    texts = [str(chunk["text"]) for chunk in chunks]

    all_embeddings: list[list[float]] = []

    text_batches = batched(
        texts,
        EMBEDDING_BATCH_SIZE,
    )

    total_batches = len(text_batches)

    for batch_index, batch in enumerate(
        text_batches,
        start=1,
    ):
        print(
            f"正在生成 Embedding："
            f"批次 {batch_index}/{total_batches}，"
            f"文本数 {len(batch)}"
        )

        batch_embeddings = embed_texts(batch)
        all_embeddings.extend(batch_embeddings)

    if len(all_embeddings) != len(chunks):
        raise RuntimeError(
            "最终向量数量与 chunk 数量不一致"
        )

    return all_embeddings


def create_collection(
    client: MilvusClient,
    vector_dimension: int,
    rebuild: bool,
) -> None:
    """创建用于保存 RAG chunk 的 collection。"""

    existing_collections = client.list_collections()

    if COLLECTION_NAME in existing_collections:
        if not rebuild:
            raise RuntimeError(
                f"Collection 已存在：{COLLECTION_NAME}\n"
                "如确认需要删除并重建，请添加 --rebuild"
            )

        print(
            f"正在删除旧 collection：{COLLECTION_NAME}"
        )

        client.drop_collection(
            collection_name=COLLECTION_NAME
        )

    schema = MilvusClient.create_schema(
        auto_id=False,
        enable_dynamic_field=False,
    )

    schema.add_field(
        field_name="id",
        datatype=DataType.INT64,
        is_primary=True,
    )

    schema.add_field(
        field_name="vector",
        datatype=DataType.FLOAT_VECTOR,
        dim=vector_dimension,
    )

    schema.add_field(
        field_name="text",
        datatype=DataType.VARCHAR,
        max_length=2048,
    )

    schema.add_field(
        field_name="source",
        datatype=DataType.VARCHAR,
        max_length=512,
    )

    schema.add_field(
        field_name="chunk_index",
        datatype=DataType.INT64,
    )

    schema.add_field(
        field_name="start_char",
        datatype=DataType.INT64,
    )

    schema.add_field(
        field_name="end_char",
        datatype=DataType.INT64,
    )

    index_params = client.prepare_index_params()

    index_params.add_index(
        field_name="vector",
        index_type="AUTOINDEX",
        metric_type="COSINE",
    )

    client.create_collection(
        collection_name=COLLECTION_NAME,
        schema=schema,
        index_params=index_params,
        consistency_level="Strong",
    )

    print(
        f"Collection 创建成功：{COLLECTION_NAME}"
    )
    print(f"向量维度：{vector_dimension}")


def build_entities(
    chunks: list[dict[str, int | str]],
    embeddings: list[list[float]],
) -> list[dict]:
    """把 chunk 与向量组合为 Milvus entity。"""

    entities: list[dict] = []

    for entity_id, (chunk, embedding) in enumerate(
        zip(chunks, embeddings),
        start=1,
    ):
        entities.append(
            {
                "id": entity_id,
                "vector": embedding,
                "text": str(chunk["text"]),
                "source": str(chunk["source"]),
                "chunk_index": int(
                    chunk["chunk_index"]
                ),
                "start_char": int(
                    chunk["start_char"]
                ),
                "end_char": int(
                    chunk["end_char"]
                ),
            }
        )

    return entities


def verify_collection(
    client: MilvusClient,
    expected_count: int,
) -> None:
    """使用普通字段查询验证数据是否存在。"""

    records = client.query(
        collection_name=COLLECTION_NAME,
        filter="id >= 1",
        output_fields=[
            "id",
            "text",
            "source",
            "chunk_index",
            "start_char",
            "end_char",
        ],
        limit=100,
    )

    print()
    print("===== 入库验证 =====")
    print(f"预期 entity 数量：{expected_count}")
    print(f"查询返回数量：{len(records)}")

    if len(records) != expected_count:
        raise RuntimeError(
            "查询返回数量与预期数量不一致"
        )

    for record in records[:3]:
        preview = record["text"][:80].replace(
            "\n",
            " ",
        )

        print()
        print(f"id：{record['id']}")
        print(f"source：{record['source']}")
        print(
            f"chunk_index："
            f"{record['chunk_index']}"
        )
        print(
            f"字符范围："
            f"{record['start_char']} - "
            f"{record['end_char']}"
        )
        print(f"正文预览：{preview}...")

    print()
    print("验证通过：知识库 chunk 已写入 Milvus")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="构建 Milvus RAG 知识库"
    )

    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="删除并重建同名 collection",
    )

    args = parser.parse_args()

    print("===== 1. 读取文档 =====")

    documents = load_documents(KNOWLEDGE_DIR)

    if not documents:
        raise RuntimeError(
            f"没有在 {KNOWLEDGE_DIR} 找到可读取文档"
        )

    print(f"成功读取文档：{len(documents)} 份")

    print()
    print("===== 2. 文本切块 =====")

    chunks = split_documents(documents)

    if not chunks:
        raise RuntimeError("没有生成任何 chunk")

    print(f"生成 chunk：{len(chunks)} 个")

    print()
    print("===== 3. 生成 Embedding =====")

    embeddings = embed_all_chunks(chunks)

    vector_dimension = len(embeddings[0])

    print(f"生成向量：{len(embeddings)} 个")
    print(f"向量维度：{vector_dimension}")

    if any(
        len(embedding) != vector_dimension
        for embedding in embeddings
    ):
        raise RuntimeError("Embedding 向量维度不一致")

    print()
    print("===== 4. 创建 Collection =====")

    client = MilvusClient(uri=MILVUS_URI)

    create_collection(
        client=client,
        vector_dimension=vector_dimension,
        rebuild=args.rebuild,
    )

    print()
    print("===== 5. 组装 Entity =====")

    entities = build_entities(
        chunks=chunks,
        embeddings=embeddings,
    )

    print(f"生成 entity：{len(entities)} 条")

    print()
    print("===== 6. 写入 Milvus =====")

    insert_result = client.insert(
        collection_name=COLLECTION_NAME,
        data=entities,
    )

    print("插入结果：")
    print(insert_result)

    print()
    print("===== 7. 验证数据 =====")

    verify_collection(
        client=client,
        expected_count=len(entities),
    )


if __name__ == "__main__":
    main()
