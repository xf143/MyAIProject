"""测试桩：在导入 main 之前替换大模型与嵌入模型。

这样接口测试就是零成本、秒级完成、不联网的：
- LLM 换成固定回答的假模型，验证的是接口契约而不是模型能力
- 嵌入模型换成确定性的哈希向量，验证检索链路能跑通而不下载 400MB 权重

真实链路的验证由仓库根目录的两个脚本负责：
- evaluate.py       —— 真实嵌入模型 + 真实检索，量化召回率
- bench_latency.py  —— 真实模型，量化响应延迟
"""

import hashlib
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# rag_core 用相对路径读取 knowledge.txt，这里切到项目根目录
os.chdir(PROJECT_ROOT)

# ---------- 替换 LLM ----------
from langchain_core.language_models.fake_chat_models import FakeListChatModel  # noqa: E402


class StubChatOpenAI(FakeListChatModel):
    """固定回答的假模型，签名与 ChatOpenAI 兼容。"""

    def __init__(self, **kwargs):
        super().__init__(responses=["【测试桩】这是一个固定的回答，用于验证接口链路。"])


import langchain_openai  # noqa: E402

langchain_openai.ChatOpenAI = StubChatOpenAI

# ---------- 替换嵌入模型 ----------
class StubEmbeddings:
    """确定性假嵌入：同样的文本永远得到同样的向量。"""

    dim = 64

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)

    def _embed(self, text):
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        vec = np.frombuffer(digest[:32], dtype=np.uint8).astype(np.float64) - 128.0
        return (vec / np.linalg.norm(vec)).tolist()


import langchain_community.embeddings as _lce  # noqa: E402

_lce.HuggingFaceEmbeddings = lambda *a, **k: StubEmbeddings()
