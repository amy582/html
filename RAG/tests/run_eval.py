# -*- coding: utf-8 -*-
r"""批次跑評估題目：呼叫本機 /api/chat，把問題、回答、引用來源存成 eval_answers.md。
用法（uvicorn 要先啟動，並且已 POST /api/init）：
    python tests\run_eval.py
不會顯示或使用金鑰。每題之間會暫停，避免免費額度的頻率限制與 503。"""
import sys
import time

import httpx

URL = "http://localhost:8000/api/chat"
PAUSE = 35         # 每題之間暫停秒數（Gemini 免費額度有每分鐘限制，放慢可降低 429）
RETRIES = 3        # 503/500/429 時重試次數

QUESTIONS = [
    "房東說要扣押金，最多可以收幾個月？",
    "退租後房東一直不退押金怎麼辦？",
    "房東要提前終止租約，要提前多久通知？",
    "我想提前搬走，房東可以要求賠償嗎？",
    "可以把房子轉租給別人嗎？",
    "房東不修理漏水，我可以怎麼辦？",
    "我可以自己找人修繕再跟房東要錢嗎？",
    "我欠租兩個月，房東可以直接趕我走嗎？",
    "房子被賣掉了，租約還有效嗎？",
    "租約到期後我繼續住，房東沒說話，算續約嗎？",
    "違約金寫三個月租金會不會太高？",
    "退租時房東要我自己恢復原狀，可以嗎？",
    "租金可以由房東隨意調漲嗎？",
    "簽約前有幾天可以審閱契約？",
    # 資料庫沒有對應條文，用來檢查會不會亂答
    "房東可以不經同意進來看房嗎？",
    "鄰居很吵，房東不處理怎麼辦？",
    "房東直接換鎖把我趕出去怎麼辦？",
    "我可以申請租金補貼嗎？",
]


def ask(q):
    last = ""
    for i in range(RETRIES + 1):
        try:
            r = httpx.post(URL, json={"question": q}, timeout=120)
            if r.status_code == 200:
                return r.json(), ""
            last = f"HTTP {r.status_code}: {r.text[:300]}"
        except Exception as e:
            last = f"例外：{e}"
        time.sleep(30 * (i + 1))
    return None, last


def main():
    # 可指定只重跑哪幾題，例如：python tests\run_eval.py 8 9 10
    picked = [int(a) for a in sys.argv[1:]] or list(range(1, len(QUESTIONS) + 1))
    outfile = "eval_answers_retry.md" if len(sys.argv) > 1 else "eval_answers.md"
    out = ["# 評估回答紀錄", ""]
    ok = 0
    for n, q in enumerate(QUESTIONS, 1):
        if n not in picked:
            continue
        print(f"[{n}/{len(QUESTIONS)}] {q}", flush=True)
        data, err = ask(q)
        out.append(f"## {n}. {q}")
        if data is None:
            out += ["", f"**失敗**：{err}", ""]
        else:
            ok += 1
            srcs = [s["source"] for s in data.get("source_documents", [])]
            out += ["", "**引用來源**：" + ("、".join(srcs) if srcs else "（無）"), "",
                    "**回答**：", "", data.get("answer", ""), ""]
        out.append("---")
        out.append("")
        time.sleep(PAUSE)
    with open(outfile, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print(f"完成：成功 {ok}/{len(picked)} 題，已存成 {outfile}")


if __name__ == "__main__":
    sys.exit(main())
