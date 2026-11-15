"""首字延迟实测：对比同步接口 /query 与流式接口 /query/stream 的响应时间。

用真实服务 + 真实大模型接口测量，**会消耗 API 额度**（2 个场景 × 2 个接口 = 每次运行 4 次调用）。

用法（在项目根目录执行）：
    python bench_latency.py

产出三个数字：
    1. cold_start   —— 服务启动到可以接收请求的时间（包含构建向量库）
    2. sync_total   —— /query 完整返回全部内容耗时
    3. ttft         —— /query/stream 收到第一个带正文的 data 帧耗时
    4. stream_total —— /query/stream 收到 [DONE] 的总耗时

流式方案的价值在于：用户看到第一个字的时间（ttft）远小于拿到完整答案的时间（sync_total）。
"""

import json
import os
import threading
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)  # rag_core 用相对路径读 .env 与 knowledge.txt

import httpx  # noqa: E402
import uvicorn  # noqa: E402

PORT = 8123
BASE_URL = f"http://127.0.0.1:{PORT}"

# 两组场景：短回答 vs 长回答
# 流式的收益与「答案长度」强相关 —— 短回答时两者几乎没差别，
# 所以必须分开测，否则会得出"流式没用"的错误结论。
SCENARIOS = [
    ("短回答（事实问答）", "SSE 的数据帧格式是怎样的？客户端怎么接收？"),
    ("长回答（要求展开说明）",
     "请详细讲解检索增强生成（RAG）的工作原理，包括它为什么能缓解大模型幻觉，"
     "以及它在哪些情况下会失效，并给出改进思路。"),
]


def wait_for_server(timeout: float = 120.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = httpx.get(f"{BASE_URL}/docs", timeout=2.0)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.3)
    return False


def main():
    t0 = time.perf_counter()
    config = uvicorn.Config("main:app", host="127.0.0.1", port=PORT,
                            log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    if not wait_for_server():
        print("服务启动超时")
        return

    cold_start = time.perf_counter() - t0
    print(f"cold_start  (启动到可用): {cold_start:.2f}s\n")

    rows = []
    for label, question in SCENARIOS:
        payload = {"question": question}

        # ---- 1. 同步接口：完整返回 ----
        t = time.perf_counter()
        r = httpx.post(f"{BASE_URL}/query", json=payload, timeout=180.0)
        sync_total = time.perf_counter() - t
        sync_text = r.json()["answer"]

        # ---- 2. 流式接口：首字延迟 + 总耗时 ----
        t = time.perf_counter()
        ttft = None
        stream_total = None
        chars = 0
        with httpx.stream("POST", f"{BASE_URL}/query/stream", json=payload,
                          timeout=180.0) as resp:
            for line in resp.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                payload_str = line[len("data: "):]
                if payload_str == "[DONE]":
                    stream_total = time.perf_counter() - t
                    break
                chunk = json.loads(payload_str)
                chars += len(chunk["text"])
                if ttft is None and chunk["text"]:
                    ttft = time.perf_counter() - t

        rows.append((label, len(sync_text), sync_total, ttft, stream_total))
        print(f"--- {label} ---")
        print(f"  答案长度      : {len(sync_text)} 字")
        print(f"  sync_total    : {sync_total:.2f}s   (/query 完整返回)")
        print(f"  ttft          : {ttft:.2f}s   (/query/stream 第一个正文字符)")
        print(f"  stream_total  : {stream_total:.2f}s   (/query/stream 收到 [DONE])")
        print(f"  流式提前量    : {sync_total - ttft:.2f}s "
              f"（用户看到第一个字的等待时间比拿到全文少 {sync_total - ttft:.2f}s）\n")

    print("=== 汇总 ===")
    print("| 场景 | 答案字数 | sync_total | ttft | stream_total | 提前量 |")
    print("|---|---|---|---|---|---|")
    for label, n, st, ttft, stt in rows:
        print(f"| {label} | {n} | {st:.2f}s | {ttft:.2f}s | {stt:.2f}s | {st - ttft:.2f}s |")
    print("\n结论：流式不改变模型生成内容的总耗时，它降低的是「用户看到第一个字」的等待时间；"
          "\n      答案越长、模型越慢，这个差距越大。短回答场景下差距接近于 0。")

    server.should_exit = True
    thread.join(timeout=10)


if __name__ == "__main__":
    main()
