from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_milvus import Milvus
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


OLLAMA_URL = "http://127.0.0.1:11434"
EMBEDDING_MODEL = "qwen3-embedding:0.6b"
CHAT_MODEL = "qwen3:4b-instruct"


def main() -> None:
    document = Document(
        page_content=(
            "Milvus 是一个向量数据库，"
            "可以保存 Embedding 并执行相似度检索。"
        ),
        metadata={
            "source": "component_test",
        },
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=30,
        chunk_overlap=5,
        separators=["\n\n", "\n", "。", "，", " ", ""],
    )

    chunks = splitter.split_documents([document])

    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_URL,
    )

    test_vector = embeddings.embed_query(
        "Milvus 负责什么？"
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "你是一个测试助手。",
            ),
            (
                "human",
                "请回答：{question}",
            ),
        ]
    )

    llm = ChatOllama(
        model=CHAT_MODEL,
        base_url=OLLAMA_URL,
        temperature=0,
    )

    print("===== Document =====")
    print(document)
    print()

    print("===== Text Splitter =====")
    print(f"chunk 数量：{len(chunks)}")

    for index, chunk in enumerate(chunks):
        print(
            f"{index}: "
            f"{chunk.page_content} | "
            f"{chunk.metadata}"
        )

    print()
    print("===== Ollama Embeddings =====")
    print(f"向量维度：{len(test_vector)}")
    print(f"向量前 5 维：{test_vector[:5]}")

    print()
    print("===== Prompt =====")
    messages = prompt.invoke(
        {
            "question": "什么是 RAG？",
        }
    )

    print(messages)

    print()
    print("===== ChatOllama =====")
    response = llm.invoke(
        "只回复：LangChain 连接 Ollama 成功"
    )

    print(response.content)

    print()
    print("===== Milvus 类导入 =====")
    print(Milvus)
    print("LangChain 核心组件验证完成")


if __name__ == "__main__":
    main()
