
from typing import Optional, Literal
from pydantic import BaseModel, Field


class CustomerIntent(BaseModel):
    intent: Literal[
        "INTERESTED",
        "NOT_INTERESTED",
        "NEED_MORE_INFO",
        "CALLBACK_REQUESTED",
        "QUERY",
        "UNKNOWN"
    ] = Field(description="Customer's detected intent")

    customer_response: str = Field(
        description="Original customer response"
    )

    topic: Optional[str] = Field(
        default=None,
        description="Topic of the customer's query, if any"
    )

    confidence: Literal[
        "HIGH",
        "MEDIUM",
        "LOW"
    ] = Field(description="Confidence in intent detection")


SYSTEM_INSTRUCTIONS = """
You are an intent detection assistant for Bajaj Markets.

Analyze the customer's latest response in the context
of the ongoing personal loan conversation.

Identify exactly one intent from:

INTERESTED:
Customer wants a personal loan or expresses clear interest.

NOT_INTERESTED:
Customer clearly declines the loan.

NEED_MORE_INFO:
Customer wants additional information before deciding.

CALLBACK_REQUESTED:
Customer asks to be contacted later.

QUERY:
Customer asks a question about the loan, eligibility,
interest rates, or other loan details.

UNKNOWN:
Customer response is unclear or unrelated.

Important rules:

1. Understand Hindi, English and Hinglish.
2. Consider the full conversation context.
3. Do not classify someone as interested merely because
   they use the word "interested" in a negative sentence.
4. Do not assume interest if the customer is only asking
   a question.
5. If the customer says "call me tomorrow", classify
   as CALLBACK_REQUESTED.
6. If the customer says "I am not sure", classify
   as NEED_MORE_INFO.
7. Return only the structured intent fields.
8. Never invent the customer's response.
"""


def get_intent_prompt(customer_response: str) -> str:
    return f"""
    Analyze this customer response and identify the intent.

    Customer response:
    {customer_response}
    """
