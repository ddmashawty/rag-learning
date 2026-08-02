from __future__ import annotations

import argparse

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_milvus import Milvus
from langchain_ollama import ChatOllama, OllamaEmbeddings
from pymilvus import MilvusClient


MILVUS_URI = "http://127.0.0.1:19530"
COLLECTION_NAME = "rag_langchain"

OLLAMA_URL = "http://127.0.0.1:11434"
EMBEDDING_MODEL = "qwen3-embedding:0.6b"
CHAT_MODEL = "qwen3:4b-instruct"


SYSTEM_PROMPT = """
你是一个本地知识库问答助手。

必须遵守以下规则：

1. 只能根据“检索资料”回答问题。
2. 不得使用检索资料之外的知识、记忆或猜测补充答案。
3. 如果检索资料不足以回答问题，只回答：
   根据当前知识库无法确定。
4. 回答中的事实应标注对应资料编号，例如：[资料1]。
5. 不得编造数字、文件名、资料编号或结论。
6. 回答应简洁、准确、直接。
""".strip()


def create_embeddings() -> OllamaEmbeddings:
    """创建 LangChain Ollama Embedding 对象。"""

    return OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_URL,
    )


def load_vector_store(
    embeddings: OllamaEmbeddings,
) -> Milvus:
    """连接已经存在的 rag_langchain collection。"""

    return Milvus(
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
        connection_args={
            "uri": MILVUS_URI,
        },
        consistency_level="Strong",
    )


def retrieve_documents(
    vector_store: Milvus,
    question: str,
    top_k: int,
) -> list[Document]:
    """将 VectorStore 转为 Retriever 并检索 Document。"""

    if top_k <= 0:
        raise ValueError("top_k 必须大于 0")

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": top_k,
        },
    )

    documents = retriever.invoke(question)

    return list(documents)


def format_context(
    documents: list[Document],
) -> str:
    """把 Retriever 返回的 Document 转成 Prompt 上下文。"""

    context_blocks: list[str] = []

    for index, document in enumerate(
        documents,
        start=1,
    ):
        source = document.metadata.get(
            "source",
            "unknown",
        )

        chunk_index = document.metadata.get(
            "chunk_index",
            "unknown",
        )

        start_char = document.metadata.get(
            "start_char",
            "unknown",
        )

        end_char = document.metadata.get(
            "end_char",
            "unknown",
        )

        block = (
            f"[资料{index}]\n"
            f"来源文件：{source}\n"
            f"文本块编号：{chunk_index}\n"
            f"字符范围：{start_char} - {end_char}\n"
            f"正文：\n{document.page_content}"
        )

        context_blocks.append(block)

    return "\n\n".join(context_blocks)


def print_documents(
    documents: list[Document],
) -> None:
    """打印 Retriever 返回的文档。"""

    print()
    print("===== Retriever 检索结果 =====")

    if not documents:
        print("没有检索到任何文档")
        return

    for rank, document in enumerate(
        documents,
        start=1,
    ):
        preview = document.page_content[
            :100
        ].replace("\n", " ")

        print()
        print(f"第 {rank} 名")
        print(
            f"来源："
            f"{document.metadata.get('source')}"
        )
        print(
            f"chunk_index："
            f"{document.metadata.get('chunk_index')}"
        )
        print(
            f"字符范围："
            f"{document.metadata.get('start_char')} - "
            f"{document.metadata.get('end_char')}"
        )
        print(f"正文预览：{preview}...")


def create_chain():
    """创建 Prompt → ChatOllama → 字符串输出链。"""

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                SYSTEM_PROMPT,
            ),
            (
                "human",
                """
以下是从本地知识库检索到的资料：

{context}

用户问题：
{question}

请严格根据检索资料回答，并标注资料编号。
""".strip(),
            ),
        ]
    )

    llm = ChatOllama(
        model=CHAT_MODEL,
        base_url=OLLAMA_URL,
        temperature=0,
    )

    output_parser = StrOutputParser()

    chain = prompt | llm | output_parser

    return chain


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LangChain + Milvus + Ollama RAG 问答"
    )

    parser.add_argument(
        "question",
        help="需要向知识库提出的问题",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Retriever 返回的文档数量，默认 3",
    )

    parser.add_argument(
        "--show-context",
        action="store_true",
        help="显示发送给大语言模型的完整上下文",
    )

    args = parser.parse_args()

    question = args.question.strip()

    if not question:
        raise ValueError("问题不能为空")

    print("===== 1. 检查 Collection =====")

    client = MilvusClient(uri=MILVUS_URI)

    if COLLECTION_NAME not in client.list_collections():
        raise RuntimeError(
            f"Collection 不存在：{COLLECTION_NAME}\n"
            "请先运行 13_build_langchain_collection.py"
        )

    print(f"Collection：{COLLECTION_NAME}")

    print()
    print("===== 2. 加载 VectorStore =====")

    embeddings = create_embeddings()

    vector_store = load_vector_store(
        embeddings=embeddings,
    )

    print("LangChain Milvus VectorStore 加载成功")

    print()
    print("===== 3. Retriever 检索 =====")
    print(f"问题：{question}")
    print(f"Top-K：{args.top_k}")

    documents = retrieve_documents(
        vector_store=vector_store,
        question=question,
        top_k=args.top_k,
    )

    if not documents:
        print("没有检索到任何资料")
        print("根据当前知识库无法确定。")
        return

    print_documents(documents)

    print()
    print("===== 4. 格式化上下文 =====")

    context = format_context(documents)

    print(f"上下文字符数：{len(context)}")

    if args.show_context:
        print()
        print("----- 完整上下文 -----")
        print(context)
        print("----- 上下文结束 -----")

    print()
    print("===== 5. 执行 LangChain =====")

    chain = create_chain()

    answer = chain.invoke(
        {
            "context": context,
            "question": question,
        }
    )

    print()
    print("===== 最终回答 =====")
    print(answer)


if __name__ == "__main__":
    main()
