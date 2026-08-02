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
            print(f"跳过空文件：{file_path}")
            continue

        relative_path = file_path.relative_to(PROJECT_ROOT)

        document = {
            "text": text,
            "source": relative_path.as_posix(),
        }

        documents.append(document)

    return documents


def main() -> None:
    documents = load_documents(KNOWLEDGE_DIR)

    print(f"成功读取 {len(documents)} 份文档")

    for index, document in enumerate(documents, start=1):
        preview = document["text"][:100].replace("\n", " ")

        print()
        print(f"文档 {index}")
        print(f"来源：{document['source']}")
        print(f"字符数：{len(document['text'])}")
        print(f"内容预览：{preview}...")


if __name__ == "__main__":
    main()
