# ========================================
# app/config.py - 系統設定集中管理
# ========================================

import os
from dotenv import load_dotenv

# 載入 .env 檔案中的環境變數
load_dotenv()


class Settings:
    """
    系統設定類別，統一管理所有可調整的參數。
    修改行為時只需改這裡，不需要動到各模組的程式碼。
    """

    # --- OpenAI 設定 ---
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o-mini")

    # --- Embedding 設定 ---
    # "openai" 使用 OpenAI API（需 key，效果好）
    # "huggingface" 使用本地模型（免費，首次需下載約 500MB）
    EMBEDDING_MODE: str = os.getenv("EMBEDDING_MODE", "openai")

    # HuggingFace 模型名稱（支援中文語意搜尋）
    HF_EMBEDDING_MODEL: str = "BAAI/bge-m3"

    # OpenAI Embedding 模型
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"

    # --- 向量資料庫設定 ---
    # "chroma"：支援持久化儲存，重啟後資料不會消失
    # "faiss"：純記憶體，速度快但重啟後需重新建立
    VECTORSTORE_TYPE: str = os.getenv("VECTORSTORE_TYPE", "chroma")
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./data/vectorstore")
    CHROMA_COLLECTION_NAME: str = "rental_law_docs"

    # --- 文件切割設定 ---
    CHUNK_SIZE: int = 500        # 每個 chunk 的最大字元數
    CHUNK_OVERLAP: int = 50      # 相鄰 chunk 之間的重疊字元數（保留上下文）

    # --- 檢索設定 ---
    RETRIEVER_TOP_K: int = int(os.getenv("RETRIEVER_TOP_K", "4"))  # 每次檢索取前 K 筆

    # --- 資料來源路徑 ---
    DATA_DIR: str = "./data/raw"


# 建立全域設定實例，其他模組 import 這個即可
settings = Settings()
