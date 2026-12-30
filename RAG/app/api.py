# ========================================
# app/api.py - FastAPI 路由定義模組
# ========================================
# 定義所有 API 端點（Endpoints）：
#   POST /api/init   - 初始化向量資料庫（首次使用或更新資料時呼叫）
#   POST /api/chat   - 主要查詢介面，接收問題回傳法律建議
#   GET  /api/health - 健康檢查，讓前端確認後端是否就緒

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field
from typing import List, Optional

from app.rag_service import get_rag_service, init_rag_service
from app.data_loader import load_all_documents, split_documents
from app.vectorstore import get_embeddings, build_vectorstore, load_vectorstore, get_retriever
from app.config import settings

import os

# 建立路由器（Router），統一掛載到 /api 前綴
router = APIRouter(prefix="/api", tags=["租屋法律助理"])


# ========================================
# Pydantic 資料模型（Request / Response）
# ========================================

class ChatRequest(BaseModel):
    """POST /api/chat 的請求格式"""
    question: str = Field(
        ...,  # ... 表示必填
        min_length=2,
        max_length=500,
        description="使用者的法律問題",
        examples=["房東可以不退押金嗎？", "租約到期前我想搬走，會有罰款嗎？"]
    )


class SourceDocument(BaseModel):
    """單筆來源法條的格式"""
    source: str = Field(description="法條來源，例如『民法第430條』")
    category: str = Field(description="法條分類，例如『修繕義務』")
    content: str = Field(description="法條原文內容")


class ChatResponse(BaseModel):
    """POST /api/chat 的回應格式"""
    answer: str = Field(description="LLM 生成的白話文法律解釋與行動建議")
    source_documents: List[SourceDocument] = Field(
        description="本次回答所參考的法律條文列表"
    )
    question: str = Field(description="原始問題（方便前端對照）")


class InitRequest(BaseModel):
    """POST /api/init 的請求格式"""
    force_rebuild: bool = Field(
        default=False,
        description="是否強制重新建立向量資料庫（即使已存在）"
    )


class InitResponse(BaseModel):
    """POST /api/init 的回應格式"""
    message: str
    document_count: int = Field(description="向量資料庫中的文件數量")
    embedding_mode: str
    vectorstore_type: str


class HealthResponse(BaseModel):
    """GET /api/health 的回應格式"""
    status: str
    rag_ready: bool = Field(description="RAG 服務是否已初始化完成")
    config: dict = Field(description="目前的系統設定摘要")


# ========================================
# API 端點實作
# ========================================

@router.post(
    "/init",
    response_model=InitResponse,
    summary="初始化向量資料庫",
    description="載入法律文件、進行向量化，並儲存到向量資料庫。首次使用或新增文件後需呼叫此端點。"
)
async def initialize_vectorstore(request: InitRequest = InitRequest()):
    """
    初始化流程：
    1. 嘗試載入既有的向量資料庫（如果 force_rebuild=False）
    2. 若不存在或 force_rebuild=True，重新建立：
       a. 讀取 data/raw/ 目錄下的法律文件
       b. 切割成 chunks
       c. 向量化並儲存
    3. 初始化 RAG 服務
    """
    try:
        embeddings = get_embeddings()
        
        # 判斷是否需要重新建立
        chroma_exists = (
            settings.VECTORSTORE_TYPE == "chroma" and 
            os.path.exists(settings.CHROMA_PERSIST_DIR)
        )
        
        if chroma_exists and not request.force_rebuild:
            # --- 載入既有資料庫（節省時間）---
            print("[初始化] 偵測到既有 Chroma 資料庫，直接載入...")
            vectorstore = load_vectorstore(embeddings)
            doc_count = vectorstore._collection.count()
        else:
            # --- 重新建立向量資料庫 ---
            print("[初始化] 重新建立向量資料庫...")
            
            # 步驟 1：載入原始文件
            raw_docs = load_all_documents(settings.DATA_DIR)
            if not raw_docs:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"在 {settings.DATA_DIR} 找不到任何文件，請確認資料目錄是否正確"
                )
            
            # 步驟 2：切割文件
            chunks = split_documents(raw_docs)
            
            # 步驟 3：向量化並建立資料庫
            vectorstore = build_vectorstore(chunks, embeddings)
            doc_count = len(chunks)
        
        # 步驟 4：初始化 RAG 服務
        retriever = get_retriever(vectorstore)
        init_rag_service(retriever)
        
        return InitResponse(
            message="✅ 向量資料庫初始化完成，系統已就緒！",
            document_count=doc_count,
            embedding_mode=settings.EMBEDDING_MODE,
            vectorstore_type=settings.VECTORSTORE_TYPE,
        )
        
    except FileNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"初始化失敗：{str(e)}"
        )


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="租屋法律問答",
    description="輸入租屋相關法律問題，系統將檢索相關法條並以白話文提供解釋與行動建議。"
)
async def chat(request: ChatRequest):
    """
    主要查詢端點。
    
    RAG 流程：
    1. 接收使用者問題
    2. Retriever 從向量資料庫搜尋最相關的法條
    3. 將法條 + 問題傳給 LLM
    4. LLM 生成白話文解釋與建議
    5. 回傳答案與來源法條
    """
    try:
        # 取得 RAG 服務實例
        rag_service = get_rag_service()
    except RuntimeError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(e)
        )
    
    try:
        # 執行 RAG 查詢
        result = rag_service.query(request.question)
        
        # 將 source_documents 轉換為 Pydantic 模型
        source_docs = [
            SourceDocument(
                source=doc["source"],
                category=doc["category"],
                content=doc["content"],
            )
            for doc in result["source_documents"]
        ]
        
        return ChatResponse(
            answer=result["answer"],
            source_documents=source_docs,
            question=request.question,
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"查詢失敗：{str(e)}"
        )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="健康檢查",
    description="確認後端服務狀態與 RAG 系統是否就緒"
)
async def health_check():
    """
    提供給前端或 DevOps 的健康檢查端點。
    可用來判斷是否需要先呼叫 /api/init。
    """
    # 檢查 RAG 服務是否已初始化
    try:
        get_rag_service()
        rag_ready = True
    except RuntimeError:
        rag_ready = False
    
    return HealthResponse(
        status="ok",
        rag_ready=rag_ready,
        config={
            "embedding_mode": settings.EMBEDDING_MODE,
            "vectorstore_type": settings.VECTORSTORE_TYPE,
            "llm_model": settings.LLM_MODEL,
            "retriever_top_k": settings.RETRIEVER_TOP_K,
        }
    )
