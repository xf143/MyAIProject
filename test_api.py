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
client=OpenAI(
	api_key=MY_API_KEY,
	base_url=MY_BASE_URL
)

response=client.chat.completions.create(
	model=MY_MODEL,
	messages=[
		{"role":"user","content":"请用一句话向我解释什么是大模型？"}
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
