# -*- coding: utf-8 -*-
"""只測檢索，不呼叫 LLM。用法：python tests\check_retrieval.py"""
import inspect
import sys

sys.path.insert(0, ".")
import app.vectorstore as vs

QUESTIONS = [
    "房東說要扣押金，最多可以收幾個月？",
    "房東要提前終止租約，要提前多久通知？",
    "房東可以不經同意進來看房嗎？",
    "押金退還要多久？房東不還怎麼辦？",
    "可以把房子轉租給別人嗎？",
    "房東不修理漏水，我可以怎麼辦？",
]


def find_retriever():
    r = vs.get_retriever
    if not inspect.signature(r).parameters:
        return r()
    for name in ("load_vectorstore", "get_vectorstore",
                 "load_vector_store", "get_vector_store"):
        if hasattr(vs, name):
            fn = getattr(vs, name)
            try:
                if inspect.signature(fn).parameters:
                    store = fn(vs.get_embeddings())
                else:
                    store = fn()
                return r(store)
            except Exception as e:
                print("嘗試", name, "失敗:", e)
    raise RuntimeError("找不到載入向量庫的函式")


print("載入模型與向量庫中（第一次可能要 1~3 分鐘）...", flush=True)
try:
    retriever = find_retriever()
except Exception as e:
    print("偵測失敗:", e)
    print("app.vectorstore 內的函式:",
          [n for n in dir(vs) if not n.startswith("_")])
    sys.exit(1)

store = getattr(retriever, "vectorstore", None)
for q in QUESTIONS:
    print("=" * 60)
    print("問題:", q)
    if store is not None and hasattr(store, "similarity_search_with_score"):
        results = store.similarity_search_with_score(q, k=4)
    else:
        results = [(d, None) for d in retriever.invoke(q)]
    for doc, score in results:
        m = doc.metadata
        s = "" if score is None else "距離=%.3f " % score
        print("  %s[%s]" % (s, m.get("source", "?")))
        print("     ", doc.page_content[:60].replace("\n", " "))
