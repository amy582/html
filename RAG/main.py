# ========================================
# main.py - FastAPI 應用程式進入點
# ========================================
# 啟動方式：
#   開發模式（自動重載）：uvicorn main:app --reload --port 8000
#   正式模式：            uvicorn main:app --host 0.0.0.0 --port 8000

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import router
from app.config import settings


# ========================================
# 應用程式生命週期管理（Lifespan）
# ========================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI 生命週期管理器。
    在 yield 之前的程式碼於「啟動時」執行，
    在 yield 之後的程式碼於「關閉時」執行。
    """
    # --- 啟動時 ---
    print("=" * 50)
    print("🏠 租屋法律智慧輔助系統啟動中...")
    print(f"   Embedding 模式：{settings.EMBEDDING_MODE}")
    print(f"   向量資料庫：{settings.VECTORSTORE_TYPE}")
    print(f"   LLM 模型：{settings.LLM_MODEL}")
    print("=" * 50)
    print("📌 提示：請呼叫 POST /api/init 初始化向量資料庫")
    
    yield  # 應用程式運行中
    
    # --- 關閉時 ---
    print("👋 系統關閉")


# ========================================
# 建立 FastAPI 應用程式實例
# ========================================
app = FastAPI(
    title="租屋法律智慧輔助系統",
    description="""
    基於 RAG（Retrieval-Augmented Generation）技術的租屋法律問答系統。
    
    ## 使用流程
    1. **初始化**：呼叫 `POST /api/init` 建立向量資料庫
    2. **查詢**：呼叫 `POST /api/chat` 進行法律問答
    3. **健康檢查**：呼叫 `GET /api/health` 確認服務狀態
    
    ## 資料來源
    - 全國法規資料庫（民法租賃相關條文）
    - 租賃住宅市場發展及管理條例
    - 內政部定型化契約範本
    """,
    version="1.0.0",
    lifespan=lifespan,
)

# ========================================
# CORS 設定（允許前端網頁跨域呼叫）
# ========================================
# 開發階段允許所有來源；正式部署時請限制為前端網域
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # 正式環境請改為 ["https://your-frontend.com"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ========================================
# 掛載路由
# ========================================
app.include_router(router)

# 根路徑重導向說明
@app.get("/", tags=["根目錄"])
async def root():
    return {
        "message": "🏠 租屋法律智慧輔助系統",
        "docs": "/docs",        # Swagger UI 互動文件
        "redoc": "/redoc",      # ReDoc 文件
        "health": "/api/health",
    }


# ========================================
# 直接執行（開發用）
# ========================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,  # 開發模式：檔案變更自動重啟
    )
