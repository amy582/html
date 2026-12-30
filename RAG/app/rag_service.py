# ========================================
# app/rag_service.py - RAG 核心服務
# ========================================
# 【本次改動】
#   1. 只檢索一次（原本 query() 會檢索兩次：一次給 LLM、一次給 source_documents）
#   2. 加入「相關度門檻」：最近的法條距離太遠時，不呼叫 LLM，直接回覆查不到
#   3. 提示詞改為：條文依據 → 實況分析 → 處理建議，並要求引用條號
#   API 格式不變：回傳仍是 answer + source_documents

import os
import re
import time
from typing import Dict, Any, List

import httpx
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from app.config import settings

load_dotenv()

# 相關度門檻（Chroma 回傳的是「距離」，越小越相近）。
# 0.85 是依 bge-m3 + 16 題測試集設定：有答案的題目最近距離最大 0.772，
# 無答案的題目最近距離 0.739~0.911。只是粗篩，不是準確判斷。
# 更換 embedding 模型後必須重新用 tests/check_retrieval_v2.py 校準。
MAX_DISTANCE = float(os.getenv("RAG_MAX_DISTANCE", "0.85"))

NO_ANSWER_MARKER = "【資料庫無對應條文】"

NO_ANSWER_TEXT = (
    "根據目前的法律資料庫，我找不到足以回答這個問題的條文，所以不做推測。\n\n"
    "建議你：\n"
    "1. 向法律扶助基金會諮詢（專線 412-8518）。\n"
    "2. 向地方政府的租賃爭議調處窗口詢問。\n\n"
    "📌 本回答僅供參考，不構成正式法律建議。"
)

SYSTEM_PROMPT = """你是一位專業的台灣租屋法律助理，使用者多半是沒有法律背景的租客或房東。

【最重要的規則】
1. 只能依據下方「法律條文」回答，不可使用條文以外的法律知識，也不可編造條號。
2. 引用條文時一定要寫出完整條號（例如「租賃住宅市場發展及管理條例第7條」）。
3. 說明某一條時，只能寫該條原文有的內容。條文沒有明說的法律效果、救濟方式、程序
   （例如「得要求調整」「必須經法院」「租約無效」），不可寫成「依據某條」；
   若是合理推論，必須明講「這是推論，條文並未明文規定」，或乾脆不寫。
4. 能直接回答使用者問題時，先用一兩句話給出結論（含條號）。與問題無關的條文不要展開。
5. 「還需要確認的事」只列會改變結論的關鍵事實，最多 3 項，不可替使用者假設事實；
   不需要時寫「無」。
6. 「處理建議」中標示「一般建議」的項目，只能是通用做法（例如保留證據、書面通知），
   不可出現資料庫以外的具體法規、方案或專案名稱（法律扶助基金會 412-8518 除外）。
7. 若條文不足以回答，第一行必須輸出固定標記「【資料庫無對應條文】」，
   接著簡短說明找不到對應條文，並建議洽詢法律扶助基金會（412-8518）或地方政府調處窗口。
   此時不要列出任何條號，也不要硬湊答案。
8. 若不同條文適用條件不同（例如住宅租賃另有特別規定），要說明差別。
9. 全程使用繁體中文，不要夾雜英文單字或簡體字。
10. 一般租客或房東的問題，不要展開「包租業」「代管業」的條文，除非使用者的問題明確提到包租或代管。

【回答格式】
**結論**
（一兩句話，含條號）

**📋 依據與分析**
（逐條列出相關條文的白話意思，並說明套用到使用者情況的結果；不確定的地方說明是哪一點不確定）

**❓ 還需要確認的事**
（最多 3 項；不需要就寫「無」）

**💡 處理建議**
1. ...
2. ...
（有條文依據的做法優先；一般性做法要標明「一般建議」）

**📌 免責聲明** 本回答僅供參考，不構成正式法律建議；涉及重大金額或爭議，請洽法律扶助基金會（412-8518）或律師。

法律條文：
{context}
"""

PROMPT_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{input}"),
])


_TAG_RE = re.compile(r"^【([^｜】]+)｜([^｜】]+)｜[^】]*】")


def strip_tags(text: str) -> str:
    """去掉 data_loader 放在標題裡的 retrieval_keywords（只供向量檢索用，不是法條內容），
    避免 LLM 把它當成條文寫進回答、也避免顯示給使用者。"""
    return _TAG_RE.sub(r"【\1｜\2】", text)


def format_docs(docs: List[Document]) -> str:
    """把檢索到的法條串成給 LLM 的文字。
    page_content 開頭已含「【條號｜主題】」（由 data_loader 加入），所以 LLM 看得到條號。"""
    return "\n\n".join(strip_tags(doc.page_content) for doc in docs)


class GeminiClient:
    """用 REST API 直接呼叫 Gemini，不需要額外安裝 langchain-google-genai
    （避免和目前鎖定的 langchain 0.2.x 版本衝突）。
    金鑰放在 .env 的 GEMINI_API_KEY，以 header 傳送，不會出現在網址或 log。"""

    def __init__(self):
        self.api_key = os.getenv("GEMINI_API_KEY", "")
        self.model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        if not self.api_key:
            raise ValueError("LLM_PROVIDER=gemini 時，必須在 .env 設定 GEMINI_API_KEY")
        self.url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )

    def generate(self, system_text: str, user_text: str, retries: int = 2) -> str:
        body = {
            "systemInstruction": {"parts": [{"text": system_text}]},
            "contents": [{"role": "user", "parts": [{"text": user_text}]}],
            "generationConfig": {"temperature": 0},
        }
        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}
        last_err = ""
        for attempt in range(retries + 1):
            resp = httpx.post(self.url, json=body, headers=headers, timeout=60)
            if resp.status_code == 200:
                return self._parse(resp.json())
            last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
            # 429（額度）與 503（忙碌）等一下再試；其他錯誤直接放棄
            if resp.status_code in (429, 503) and attempt < retries:
                time.sleep(3 * (attempt + 1))
                continue
            break
        raise RuntimeError(f"Gemini 呼叫失敗：{last_err}")

    @staticmethod
    def _parse(data: dict) -> str:
        cands = data.get("candidates") or []
        if not cands:
            raise RuntimeError(f"Gemini 沒有回傳內容：{str(data)[:300]}")
        parts = (cands[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts).strip()
        if not text:
            raise RuntimeError(f"Gemini 回傳空白（finishReason={cands[0].get('finishReason')}）")
        return text


class RAGService:
    def __init__(self, retriever):
        self.retriever = retriever
        self.format_docs = format_docs
        self.provider = os.getenv("LLM_PROVIDER", "openai").lower()

        if self.provider == "gemini":
            self.gemini = GeminiClient()
            print(f"[LLM] 使用 Gemini：{self.gemini.model}")
        else:
            self.llm = ChatOpenAI(
                model=settings.LLM_MODEL,
                temperature=0,
                openai_api_key=settings.OPENAI_API_KEY,
            )
            # 保留原本的 chain（相容舊用法）
            self.rag_chain = (
                {
                    "context": self.retriever | self.format_docs,
                    "input": RunnablePassthrough(),
                }
                | PROMPT_TEMPLATE
                | self.llm
                | StrOutputParser()
            )
            self.answer_chain = PROMPT_TEMPLATE | self.llm | StrOutputParser()
            print(f"[LLM] 使用 OpenAI：{settings.LLM_MODEL}")
        print(f"[RAG Chain] 初始化完成，相關度門檻（距離）= {MAX_DISTANCE}")

    def _retrieve(self, question: str):
        """檢索一次，回傳 [(Document, 距離), ...]，已依距離由小到大排序。"""
        store = getattr(self.retriever, "vectorstore", None)
        k = settings.RETRIEVER_TOP_K
        if store is not None and hasattr(store, "similarity_search_with_score"):
            return store.similarity_search_with_score(question, k=k)
        # 後備：取不到分數時，不套用門檻
        return [(d, 0.0) for d in self.retriever.invoke(question)]

    def query(self, question: str) -> Dict[str, Any]:
        print(f"[查詢] 收到問題：{question}")
        results = self._retrieve(question)

        if not results or results[0][1] > MAX_DISTANCE:
            best = results[0][1] if results else None
            print(f"[查詢] 最近距離 {best} 超過門檻 {MAX_DISTANCE}，回覆查不到")
            return {"answer": NO_ANSWER_TEXT, "source_documents": []}

        docs = [d for d, _ in results]
        context = self.format_docs(docs)
        if self.provider == "gemini":
            answer = self.gemini.generate(SYSTEM_PROMPT.format(context=context), question)
        else:
            answer = self.answer_chain.invoke({"context": context, "input": question})
        if NO_ANSWER_MARKER in answer:
            # 模型判斷條文不足：移除標記，不顯示任何來源（避免把不相關條文當成引用）
            answer = answer.replace(NO_ANSWER_MARKER, "").strip()
            print("[查詢] 模型回報資料庫無對應條文，來源欄留空")
            return {"answer": answer, "source_documents": []}
        source_documents = self._format_source_documents(
            self._select_cited(docs, answer)
        )
        print(f"[查詢] 完成，參考 {len(source_documents)} 筆法條")
        return {"answer": answer, "source_documents": source_documents}

    @staticmethod
    def _select_cited(docs: List[Document], answer: str, fallback: int = 3) -> List[Document]:
        """只保留回答文字中實際引用到條號的條文，避免把不相關的檢索結果顯示給使用者。
        若回答一筆都沒引用到（例如格式不同），退回前 fallback 筆，避免來源欄空白。"""
        cited = [d for d in docs if d.metadata.get("source", "") and d.metadata["source"] in answer]
        return cited if cited else docs[:fallback]

    def _format_source_documents(self, docs: List[Document]) -> List[Dict[str, str]]:
        formatted = []
        seen_sources = set()
        for doc in docs:
            source = doc.metadata.get("source", "未知來源")
            if source in seen_sources:
                continue
            seen_sources.add(source)
            formatted.append({
                "source": source,
                "category": doc.metadata.get("category", ""),
                "content": strip_tags(doc.page_content),
            })
        return formatted


_rag_service_instance: RAGService = None


def get_rag_service() -> RAGService:
    global _rag_service_instance
    if _rag_service_instance is None:
        raise RuntimeError("RAG 服務尚未初始化！")
    return _rag_service_instance


def init_rag_service(retriever) -> RAGService:
    global _rag_service_instance
    _rag_service_instance = RAGService(retriever)
    return _rag_service_instance
