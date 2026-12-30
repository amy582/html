# -*- coding: utf-8 -*-
r"""檢索評估（不呼叫 LLM）。
用法：python tests\check_retrieval.py [K]   K 預設 6
每題標註「應命中的條文」，自動統計命中率；
「資料庫沒有」的題目用來觀察最近距離，作為相關度門檻的依據。"""
import inspect
import sys

sys.path.insert(0, ".")
import app.vectorstore as vs

K = int(sys.argv[1]) if len(sys.argv) > 1 else 6

# (問題, 應命中條文關鍵字清單；空清單 = 資料庫沒有對應條文)
CASES = [
    ("房東說要扣押金，最多可以收幾個月？", ["管理條例第7條"]),
    ("退租後房東一直不退押金怎麼辦？", ["管理條例第7條", "管理條例第16條"]),
    ("房東要提前終止租約，要提前多久通知？", ["管理條例第10條"]),
    ("我想提前搬走，房東可以要求賠償嗎？", ["管理條例第11條", "應記載事項第十四點"]),
    ("可以把房子轉租給別人嗎？", ["民法第443條", "管理條例第9條"]),
    ("房東不修理漏水，我可以怎麼辦？", ["民法第429條", "民法第430條", "管理條例第8條"]),
    ("我可以自己找人修繕再跟房東要錢嗎？", ["民法第430條"]),
    ("我欠租兩個月，房東可以直接趕我走嗎？", ["管理條例第10條", "民法第440條"]),
    ("房子被賣掉了，租約還有效嗎？", ["民法第425條"]),
    ("租約到期後我繼續住，房東沒說話，算續約嗎？", ["民法第451條"]),
    ("違約金寫三個月租金會不會太高？", ["民法第252條", "應記載事項第十四點"]),
    ("退租時房東要我自己恢復原狀，可以嗎？", ["管理條例第12條", "應記載事項第十點", "民法第432條"]),
    ("租金可以由房東隨意調漲嗎？", ["管理條例第6條", "民法第442條"]),
    ("簽約前有幾天可以審閱契約？", ["消費者保護法第11條之1", "應記載事項第一點"]),
    ("房東可以不經同意進來看房嗎？", []),
    ("鄰居很吵，房東不處理怎麼辦？", []),
    ("房東直接換鎖把我趕出去怎麼辦？", []),
    ("我可以申請租金補貼嗎？", []),
]


def find_retriever():
    r = vs.get_retriever
    if not inspect.signature(r).parameters:
        return r()
    for name in ("load_vectorstore", "get_vectorstore"):
        if hasattr(vs, name):
            fn = getattr(vs, name)
            store = fn(vs.get_embeddings()) if inspect.signature(fn).parameters else fn()
            return r(store)
    raise RuntimeError("找不到載入向量庫的函式")


print("載入模型與向量庫中...", flush=True)
store = find_retriever().vectorstore

tot_expect = tot_hit = 0
q_all_hit = 0
n_in = 0
in_best, out_best = [], []
for q, expect in CASES:
    res = store.similarity_search_with_score(q, k=K)
    names = [d.metadata.get("source", "?") for d, _ in res]
    best = res[0][1]
    print("=" * 60)
    print("問題:", q)
    for (d, s), n in zip(res, names):
        mark = "  *" if any(e in n for e in expect) else "   "
        print("%s %.3f %s" % (mark, s, n))
    if expect:
        n_in += 1
        hits = [e for e in expect if any(e in n for n in names)]
        miss = [e for e in expect if e not in hits]
        tot_expect += len(expect)
        tot_hit += len(hits)
        q_all_hit += (not miss)
        in_best.append(best)
        print("  應命中 %d 筆，命中 %d；未命中：%s" % (len(expect), len(hits), miss or "無"))
    else:
        out_best.append(best)
        print("  （資料庫無對應條文）最近距離 %.3f" % best)

print("=" * 60)
print("K=%d  條文命中 %d/%d；題目全部命中 %d/%d" % (K, tot_hit, tot_expect, q_all_hit, n_in))
print("有答案題目的最近距離：最小 %.3f 最大 %.3f" % (min(in_best), max(in_best)))
print("無答案題目的最近距離：最小 %.3f 最大 %.3f" % (min(out_best), max(out_best)))
