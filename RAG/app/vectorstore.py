# ========================================
# app/vectorstore.py - 向量化與向量資料庫模組
# ========================================
# 負責：
#   1. 初始化 Embedding 模型（OpenAI 或 HuggingFace）
#   2. 建立向量資料庫（Chroma 或 FAISS）
#   3. 提供向量資料庫的讀取與重建功能

from typing import List
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever

from app.config import settings


def get_embeddings():
    """
    根據設定檔的 EMBEDDING_MODE，回傳對應的 Embedding 模型。
    
    - openai: 使用 OpenAI text-embedding-3-small（需 API Key，效果佳）
    - huggingface: 使用本地 sentence-transformers 模型（免費，支援中文）
    
    Returns:
        Embeddings 物件（OpenAIEmbeddings 或 HuggingFaceEmbeddings）
    """
    mode = settings.EMBEDDING_MODE.lower()
    
    if mode == "openai":
        # ---- 方案一：OpenAI Embedding ----
        # 優點：語意品質高，維度 1536
        # 缺點：每次呼叫需費用（約 $0.02/1M tokens）
        from langchain_openai import OpenAIEmbeddings
        
        if not settings.OPENAI_API_KEY:
            raise ValueError("使用 OpenAI Embedding 時，必須在 .env 設定 OPENAI_API_KEY")
        
        embeddings = OpenAIEmbeddings(
            model=settings.OPENAI_EMBEDDING_MODEL,
            openai_api_key=settings.OPENAI_API_KEY,
        )
        print(f"[Embedding] 使用 OpenAI 模型：{settings.OPENAI_EMBEDDING_MODEL}")
        
    elif mode == "huggingface":
        # ---- 方案二：HuggingFace 本地 Embedding ----
        # 優點：完全免費，支援多語言（含中文），隱私安全
        # 缺點：首次執行需下載模型（約 500MB），速度略慢
        from langchain_community.embeddings import HuggingFaceEmbeddings
        
        embeddings = HuggingFaceEmbeddings(
            model_name=settings.HF_EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},  # 改為 "cuda" 可使用 GPU 加速
            encode_kwargs={"normalize_embeddings": True},  # L2 正規化，提升餘弦相似度準確性
        )
        print(f"[Embedding] 使用 HuggingFace 模型：{settings.HF_EMBEDDING_MODEL}")
        
    else:
        raise ValueError(f"不支援的 EMBEDDING_MODE：{mode}，請選擇 'openai' 或 'huggingface'")
    
    return embeddings


def build_vectorstore(chunks: List[Document], embeddings):
    """
    將切割好的 Document chunks 向量化並建立向量資料庫。
    
    支援兩種向量資料庫：
    - Chroma：支援持久化到磁碟，系統重啟後不需重新建立
    - FAISS：純記憶體，速度快，適合快速測試
    
    Args:
        chunks: 切割後的 Document 列表
        embeddings: Embedding 模型實例
        
    Returns:
        vectorstore: 向量資料庫實例
    """
    db_type = settings.VECTORSTORE_TYPE.lower()
    
    if db_type == "chroma":
        # ---- Chroma 向量資料庫 ----
        # 資料會持久化儲存於 CHROMA_PERSIST_DIR 目錄
        from langchain_community.vectorstores import Chroma
        
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=settings.CHROMA_PERSIST_DIR,
            collection_name=settings.CHROMA_COLLECTION_NAME,
        )
        print(f"[向量資料庫] Chroma 建立完成，儲存於：{settings.CHROMA_PERSIST_DIR}")
        
    elif db_type == "faiss":
        # ---- FAISS 向量資料庫 ----
        # 純記憶體，適合開發測試；如需儲存可呼叫 vectorstore.save_local()
        from langchain_community.vectorstores import FAISS
        
        vectorstore = FAISS.from_documents(
            documents=chunks,
            embedding=embeddings,
        )
        print("[向量資料庫] FAISS 建立完成（記憶體模式）")
        
    else:
        raise ValueError(f"不支援的 VECTORSTORE_TYPE：{db_type}，請選擇 'chroma' 或 'faiss'")
    
    return vectorstore


def load_vectorstore(embeddings):
    """
    載入已存在的向量資料庫（不需重新向量化）。
    
    僅適用於 Chroma（FAISS 純記憶體模式無法持久化載入）。
    
    Args:
        embeddings: Embedding 模型實例（需與建立時相同）
        
    Returns:
        vectorstore: 向量資料庫實例
    """
    db_type = settings.VECTORSTORE_TYPE.lower()
    
    if db_type == "chroma":
        from langchain_community.vectorstores import Chroma
        import os
        
        if not os.path.exists(settings.CHROMA_PERSIST_DIR):
            raise FileNotFoundError(
                f"找不到 Chroma 資料庫：{settings.CHROMA_PERSIST_DIR}\n"
                "請先執行 /api/init 初始化向量資料庫"
            )
        
        vectorstore = Chroma(
            persist_directory=settings.CHROMA_PERSIST_DIR,
            embedding_function=embeddings,
            collection_name=settings.CHROMA_COLLECTION_NAME,
        )
        print(f"[向量資料庫] 已載入既有 Chroma 資料庫，文件數：{vectorstore._collection.count()}")
        return vectorstore
        
    else:
        # FAISS 每次啟動都需重新建立（或改用 save_local / load_local）
        raise ValueError("FAISS 模式需使用 build_vectorstore() 重新建立，或改用 Chroma 持久化模式")


def get_retriever(vectorstore) -> VectorStoreRetriever:
    """
    從向量資料庫建立 Retriever（檢索器）。
    
    Retriever 是 RAG 流程的核心，負責根據問題找出最相關的法條。
    
    Args:
        vectorstore: 向量資料庫實例
        
    Returns:
        VectorStoreRetriever: 可直接傳入 RetrievalQA chain 的檢索器
    """
    retriever = vectorstore.as_retriever(
        search_type="similarity",          # 使用餘弦相似度搜尋
        search_kwargs={"k": settings.RETRIEVER_TOP_K},  # 返回最相關的 Top-K 筆
    )
    print(f"[Retriever] 初始化完成，每次查詢返回 Top-{settings.RETRIEVER_TOP_K} 筆")
    return retriever
