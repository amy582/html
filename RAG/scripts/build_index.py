import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()
from app.data_loader import load_all_documents, split_documents
from app.vectorstore import build_vectorstore, get_embeddings
from app.config import settings


def main():
    s = settings

    print("=" * 50)
    print("  租屋法律 RAG - 向量資料庫建置工具")
    print("=" * 50)
    print(f"資料來源：{s.DATA_DIR}")

    print("[1/3] 載入法律文件...")
    documents = load_all_documents(s.DATA_DIR)
    if not documents:
        print("❌ 錯誤：data/raw/ 中沒有找到任何文件")
        sys.exit(1)
    print(f"    ✅ 載入 {len(documents)} 筆文件")

    print("[2/3] 切割文件 (Chunking)...")
    chunked_docs = split_documents(documents)
    print(f"    ✅ 切割完成，共 {len(chunked_docs)} 個 Chunk")

    print("[3/3] 向量化並建立 FAISS 索引...")
    from app.vectorstore import get_embeddings
    embeddings = get_embeddings()
    vectorstore = build_vectorstore(chunked_docs, embeddings)
    print(f"    ✅ 向量資料庫已儲存至 {s.CHROMA_PERSIST_DIR}")

    print()
    print("🎉 建置完成！現在可以啟動服務：")
    print("   uvicorn main:app --reload --port 8000")


if __name__ == "__main__":
    main()