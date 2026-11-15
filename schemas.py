from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """请求体。

    min_length=1：空字符串会被拒绝，避免白白触发一次无意义的模型调用。
    max_length=2000：限制输入长度，避免超长输入打爆 token 预算。
    """

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="用户提出的问题",
    )


class QueryResponse(BaseModel):
    """响应体。"""

    answer: str = Field(..., description="基于检索到的上下文生成的回答")
