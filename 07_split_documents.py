from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge"

SUPPORTED_SUFFIXES = {".md", ".txt"}


def load_documents(directory: Path) -> list[dict[str, str]]:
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
    chunk_size: int = 180,
    chunk_overlap: int = 40,
) -> list[dict[str, int | str]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap 不能小于 0")

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必须小于 chunk_size")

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
    chunk_size: int = 180,
    chunk_overlap: int = 40,
) -> list[dict[str, int | str]]:
    all_chunks: list[dict[str, int | str]] = []

    for document in documents:
        document_chunks = split_text(
            text=document["text"],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        for chunk_index, chunk in enumerate(document_chunks):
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


def main() -> None:
    documents = load_documents(KNOWLEDGE_DIR)

    chunks = split_documents(
        documents=documents,
        chunk_size=180,
        chunk_overlap=40,
    )

    print(f"读取文档数量：{len(documents)}")
    print(f"生成 chunk 数量：{len(chunks)}")

    for index, chunk in enumerate(chunks, start=1):
        print()
        print("=" * 60)
        print(f"全局序号：{index}")
        print(f"来源：{chunk['source']}")
        print(f"文档内 chunk_index：{chunk['chunk_index']}")
        print(
            f"字符范围："
            f"{chunk['start_char']} - {chunk['end_char']}"
        )
        print(f"字符数：{len(str(chunk['text']))}")
        print("正文：")
        print(chunk["text"])


if __name__ == "__main__":
    main()
