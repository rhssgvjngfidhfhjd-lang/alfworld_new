#!/usr/bin/env python3
"""极简 OpenAI API 连接测试"""
import os
import httpx
from dotenv import load_dotenv
from openai import OpenAI
 
load_dotenv()

proxy = os.getenv("ALL_PROXY")
 
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
    http_client=httpx.Client(proxy=proxy, trust_env=False) if proxy else None,
    default_headers={
        "X-Application-Name": os.getenv("X_APPLICATION_NAME")
    }
)
 
# 列出可用模型
for m in client.models.list().data:
    print(m.id)
 
# 发送测试请求
resp = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Hi! Who are you?"}],
)
 
print(resp.choices[0].message.content)
print()
print(resp)
