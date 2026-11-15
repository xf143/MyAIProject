# 学习期脚本

这两个脚本写于本项目之前，是我学习大模型 API 调用和 RAG 全链路的练习过程，
**与 FastAPI 服务没有代码依赖关系**（`main.py` / `rag_core.py` 不 import 它们）。

| 文件 | 内容 |
|---|---|
| `01_api_call_demo.py` | 直接调用 OpenAI 兼容接口，打印回复与 token 账单 |
| `02_rag_pipeline_demo.py` | 命令行版 RAG 完整链路：加载 → 切分 → 向量化 → 检索 → 生成 |

## 为什么放在这里而不是项目根目录

它们**故意不叫 `test_*.py`**。pytest 默认收集 `test_*.py` / `*_test.py`，
而这两个脚本把调用写在模块顶层，一旦被 pytest 收集，导入阶段就会：

1. 下载 / 加载向量模型并重建向量库（实测约 20 秒）
2. 真实发起大模型 API 请求（消耗额度）
3. 最后因为没有任何测试函数而以 exit code 5（no tests collected）报错

所以在学习过程中把它们统一迁到 `notes/` 并重命名，让 pytest 不再误伤。
真正的接口回归测试如果需要，应放在 `tests/` 下，用 `TestClient` + mock 实现。

## 运行方式

```powershell
python notes/01_api_call_demo.py
python notes/02_rag_pipeline_demo.py
```

注意 `02_rag_pipeline_demo.py` 用相对路径读取 `knowledge.txt`，
**需要在项目根目录下执行**，否则会报 FileNotFoundError。
