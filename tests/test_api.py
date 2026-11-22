"""接口回归测试：验证 /query 与 /query/stream 的对外契约。

运行：
    pytest -q

零 API 成本、秒级完成（LLM 与嵌入模型都在 conftest.py 里做了桩替换）。
"""

import json

import pytest
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)
QUESTION = "SSE 的数据帧格式是怎样的？客户端怎么接收？"


def test_docs_endpoint_available():
    """Swagger UI 能打开，说明应用正常启动且路由已注册。"""
    assert client.get("/docs").status_code == 200


def test_root_returns_service_info():
    """根路径返回服务信息与接口索引，不再是 404。"""
    resp = client.get("/")
    assert resp.status_code == 200
    body = resp.json()
    assert "service" in body
    assert "endpoints" in body
    assert "POST /query/stream" in body["endpoints"]


def test_demo_page_served():
    """浏览器端流式演示页能打开，且包含消费 SSE 的前端代码。"""
    resp = client.get("/demo")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "ReadableStream" in resp.text


def test_openapi_schema_has_tags_and_summaries():
    """路由带 tags 和 summary，生成的接口文档才是可读的。"""
    schema = client.get("/openapi.json").json()
    for path in ("/query", "/query/stream"):
        op = schema["paths"][path]["post"]
        assert op["tags"] == ["RAG"]
        assert op.get("summary")


def test_query_returns_answer():
    """同步接口：200 + answer 字段且非空。"""
    resp = client.post("/query", json={"question": QUESTION})
    assert resp.status_code == 200
    body = resp.json()
    assert "answer" in body
    assert isinstance(body["answer"], str)
    assert body["answer"].strip()


def test_query_rejects_missing_field():
    """缺字段返回 422，而不是 500。"""
    resp = client.post("/query", json={})
    assert resp.status_code == 422


def test_query_rejects_empty_payload():
    """空 body 同样被 Pydantic 拦下。"""
    resp = client.post("/query", json={"question": ""})
    assert resp.status_code == 422


def test_stream_returns_sse_content_type():
    """流式接口返回的是 text/event-stream。"""
    resp = client.post("/query/stream", json={"question": QUESTION})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")


def test_stream_emits_data_frames_and_done_marker():
    """流式接口：每一帧是 data: {"text": ...}，最后一帧是 data: [DONE]。"""
    resp = client.post("/query/stream", json={"question": QUESTION})
    lines = [ln for ln in resp.text.splitlines() if ln.startswith("data: ")]
    assert lines, "没有收到任何 data 帧"

    first = json.loads(lines[0][len("data: "):])
    assert "text" in first
    assert isinstance(first["text"], str)

    assert lines[-1] == "data: [DONE]", "最后一帧必须是 [DONE] 结束标记"


def test_stream_frames_are_all_valid_json():
    """除 [DONE] 外，每一帧都必须是合法 JSON。"""
    resp = client.post("/query/stream", json={"question": QUESTION})
    for line in resp.text.splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[len("data: "):]
        if payload == "[DONE]":
            continue
        json.loads(payload)


@pytest.mark.parametrize("path", ["/query", "/query/stream"])
def test_both_endpoints_respond(path):
    """两个接口都可用，不会 404。"""
    resp = client.post(path, json={"question": QUESTION})
    assert resp.status_code == 200
