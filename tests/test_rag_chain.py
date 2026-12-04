import asyncio
from types import SimpleNamespace

from rag import chain


class FakeAzureClient:
    def __init__(self, response_text: str) -> None:
        self.response_text = response_text
        self.chat = SimpleNamespace(completions=self)
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=self.response_text)
                )
            ]
        )


def test_classifies_hindi_information_question_as_english_search_query() -> None:
    client = FakeAzureClient("QUESTION: What documents are required for a personal loan?")

    search_query = asyncio.run(
        chain.classify_customer_message(
            client,
            "deployment",
            "Personal loan ke liye kaunse documents chahiye?",
        )
    )

    assert search_query == "What documents are required for a personal loan?"
    assert client.calls[0]["temperature"] == 0


def test_classifies_refusal_as_conversation() -> None:
    client = FakeAzureClient("CONVERSATION")

    search_query = asyncio.run(
        chain.classify_customer_message(
            client,
            "deployment",
            "नहीं",
        )
    )

    assert search_query is None


def test_answer_uses_retrieved_context_only(monkeypatch) -> None:
    client = FakeAzureClient("Common documents include PAN Card and Aadhaar Card.")
    monkeypatch.setattr(
        chain,
        "retrieve_context",
        lambda _query, top_k: [
            {"text": "Common documents include PAN Card and Aadhaar Card.", "score": 0.8}
        ],
    )

    answer = asyncio.run(
        chain.answer_question(
            client,
            "deployment",
            "What documents are needed?",
            "What documents are needed?",
        )
    )

    assert answer == "Common documents include PAN Card and Aadhaar Card."
    assert client.calls[0]["model"] == "deployment"
    assert "PAN Card and Aadhaar Card" in client.calls[0]["messages"][1]["content"]


def test_answer_returns_unsupported_when_knowledge_does_not_support_it(monkeypatch) -> None:
    client = FakeAzureClient(chain.NO_SUPPORTED_ANSWER)
    monkeypatch.setattr(
        chain,
        "retrieve_context",
        lambda _query, top_k: [{"text": "Loan facts.", "score": 0.8}],
    )

    answer = asyncio.run(
        chain.answer_question(
            client,
            "deployment",
            "What exact interest rate will I get?",
            "What exact interest rate will I get?",
        )
    )

    assert answer is None
