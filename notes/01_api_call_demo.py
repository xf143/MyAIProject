"""学习期脚本：直接调用 OpenAI 兼容接口，打印回复与 token 账单。

这是本项目开发之前学习 API 调用时的练习脚本，和 FastAPI 服务没有代码关系，
保留在这里是为了记录学习轨迹。注意：脚本顶层会真实发起 API 请求并消耗额度，
因此它**不叫 test_*.py**，避免被 pytest 当作测试模块收集。
"""

import os
from dotenv import load_dotenv
from openai import OpenAI

# 1. 加载 .env 文件
load_dotenv()

# 2. 从环境变量中获取
# 加个空字符串 "" 作为保底默认值
MY_API_KEY = os.getenv("MY_API_KEY", "")
MY_BASE_URL = os.getenv("MY_BASE_URL", "")
MY_MODEL = os.getenv("MY_MODEL", "")
# 3. 塞给客户端
os.environ["OPENAI_API_KEY"] = MY_API_KEY
os.environ["OPENAI_BASE_URL"] = MY_BASE_URL
client = OpenAI(
    api_key=MY_API_KEY,
    base_url=MY_BASE_URL
)

response = client.chat.completions.create(
    model=MY_MODEL,
    messages=[
        {"role": "user", "content": "请用一句话向我解释什么是大模型？"}
    ]
)

print("\n--- 大模型的回复 ---\n")
print(response.choices[0].message.content)

print("\n--- 账单明细 ---")
if response.usage:
    print(f"你发送的输入 Token: {response.usage.prompt_tokens}")
    print(f"大模型回复的输出 Token: {response.usage.completion_tokens}")
    print(f"本次总共消耗 Token: {response.usage.total_tokens}")
else:
    print("该平台未返回 Token 使用量信息")
