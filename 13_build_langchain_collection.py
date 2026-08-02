from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_milvus import Milvus
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pymilvus import MilvusClient


PROJECT_ROOT = Path(__file__).resolve().parent
KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge"

SUPPORTED_SUFFIXES = {".md", ".txt"}

MILVUS_URI = "http://127.0.0.1:19530"
COLLECTION_NAME = "rag_langchain"

OLLAMA_URL = "http://127.0.0.1:11434"
EMBEDDING_MODEL = "qwen3-embedding:0.6b"

CHUNK_SIZE = 180
CHUNK_OVERLAP = 40


def load_documents(directory: Path) -> list[Document]:
    """使用 LangChain TextLoader 读取 Markdown 和 TXT 文件。"""

    documents: list[Document] = []

    for file_path in sorted(directory.rglob("*")):
        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue

        loader = TextLoader(
            file_path=str(file_path),
            encoding="utf-8",
            autodetect_encoding=False,
        )

        loaded_documents = loader.load()

        relative_source = file_path.relative_to(
            PROJECT_ROOT
        ).as_posix()

        for document in loaded_documents:
            if not document.page_content.strip():
                print(f"跳过空文件：{relative_source}")
                continue

            # TextLoader 默认可能保存绝对路径，
            # 这里统一改成项目内相对路径。
            document.metadata["source"] = relative_source
            document.metadata["file_type"] = (
                file_path.suffix.lower()
            )

            documents.append(document)

    return documents


def split_documents(
    documents: list[Document],
) -> list[Document]:
    """使用 LangChain 递归文本切分器生成 chunk。"""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=[
            "\n\n",
            "\n",
            "。",
            "！",
            "？",
            "；",
            "，",
            " ",
            "",
        ],
        is_separator_regex=False,
        add_start_index=True,
    )

    chunks = splitter.split_documents(documents)

    # 为每份原始文档单独计算 chunk_index。
    source_counters: dict[str, int] = defaultdict(int)

    for chunk in chunks:
        source = str(chunk.metadata["source"])

        chunk_index = source_counters[source]
        source_counters[source] += 1

        start_char = int(
            chunk.metadata.pop("start_index", -1)
        )

        end_char = (
            start_char + len(chunk.page_content)
            if start_char >= 0
            else -1
        )

        chunk.metadata["chunk_index"] = chunk_index
        chunk.metadata["start_char"] = start_char
        chunk.metadata["end_char"] = end_char

    return chunks


def create_embeddings() -> OllamaEmbeddings:
    """创建 LangChain Ollama Embedding 对象。"""

    return OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_URL,
    )


def build_vector_store(
    chunks: list[Document],
    rebuild: bool,
) -> Milvus:
    """使用 Milvus.from_documents 创建并写入知识库。"""

    client = MilvusClient(uri=MILVUS_URI)
    existing_collections = client.list_collections()

    if COLLECTION_NAME in existing_collections:
        if not rebuild:
            raise RuntimeError(
                f"Collection 已存在：{COLLECTION_NAME}\n"
                "确认需要删除并重建时，请添加 --rebuild"
            )

        print(
            f"将删除并重建旧 collection："
            f"{COLLECTION_NAME}"
        )

    embeddings = create_embeddings()

    vector_store = Milvus.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        connection_args={
            "uri": MILVUS_URI,
        },
        index_params={
            "index_type": "AUTOINDEX",
            "metric_type": "COSINE",
        },
        consistency_level="Strong",
        drop_old=rebuild,
    )

    return vector_store


def verify_vector_store(
    vector_store: Milvus,
) -> None:
    """执行一次语义搜索，验证 collection 可以检索。"""

    question = "Milvus 的 Python 客户端端口是多少？"

    results = vector_store.similarity_search_with_score(
        query=question,
        k=3,
    )

    print()
    print("===== 语义检索验证 =====")
    print(f"问题：{question}")
    print(f"返回数量：{len(results)}")

    for rank, (document, score) in enumerate(
        results,
        start=1,
    ):
        preview = document.page_content[
            :100
        ].replace("\n", " ")

        print()
        print(f"第 {rank} 名")
        print(f"分数：{score}")
        print(
            f"来源："
            f"{document.metadata.get('source')}"
        )
        print(
            f"chunk_index："
            f"{document.metadata.get('chunk_index')}"
        )
        print(f"正文预览：{preview}...")


def print_chunk_examples(
    chunks: list[Document],
) -> None:
    """打印前几个 LangChain Document chunk。"""

    print()
    print("===== Chunk 示例 =====")

    for index, chunk in enumerate(
        chunks[:3],
        start=1,
    ):
        print()
        print(f"Chunk {index}")
        print(f"正文：{chunk.page_content}")
        print(f"Metadata：{chunk.metadata}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="使用 LangChain 创建 Milvus 知识库"
    )

    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="删除并重建 rag_langchain collection",
    )

    args = parser.parse_args()

    print("===== 1. TextLoader 读取文档 =====")

    documents = load_documents(KNOWLEDGE_DIR)

    if not documents:
        raise RuntimeError(
            f"没有在 {KNOWLEDGE_DIR} 中找到可读取文档"
        )

    print(f"读取原始文档：{len(documents)} 份")

    print()
    print("===== 2. RecursiveCharacterTextSplitter =====")

    chunks = split_documents(documents)

    if not chunks:
        raise RuntimeError("没有生成任何 chunk")

    print(f"生成 chunk：{len(chunks)} 个")

    print_chunk_examples(chunks)

    print()
    print("===== 3. Milvus.from_documents =====")

    vector_store = build_vector_store(
        chunks=chunks,
        rebuild=args.rebuild,
    )

    print(
        f"Collection 创建并写入成功："
        f"{COLLECTION_NAME}"
    )

    print()
    print("===== 4. 验证检索 =====")

    verify_vector_store(vector_store)


if __name__ == "__main__":
    main()
