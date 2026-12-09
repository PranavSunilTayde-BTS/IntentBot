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

    classification = asyncio.run(
        chain.classify_customer_message(
            client,
            "deployment",
            "Personal loan ke liye kaunse documents chahiye?",
        )
    )

    assert classification == (
        "PERSONAL_LOAN_QUERY",
        "What documents are required for a personal loan?",
    )
    assert client.calls[0]["temperature"] == 0


def test_classifies_text_around_category_label() -> None:
    client = FakeAzureClient(
        "The appropriate category is PERSONAL_LOAN_QUERY: "
        "What documents are required for a personal loan?"
    )

    classification = asyncio.run(
        chain.classify_customer_message(
            client,
            "deployment",
            "Personal loan ke liye kaunse documents chahiye?",
        )
    )

    assert classification == (
        "PERSONAL_LOAN_QUERY",
        "What documents are required for a personal loan?",
    )


def test_classifier_distinguishes_general_guidance_from_personal_decisions() -> None:
    client = FakeAzureClient(
        "PERSONAL_LOAN_QUERY: What factors affect personal loan interest rates?"
    )

    classification = asyncio.run(
        chain.classify_customer_message(
            client,
            "deployment",
            "मुझे आरओआई के बारे में बताओ।",
        )
    )
    classifier_instructions = client.calls[0]["messages"][0]["content"]

    assert classification == (
        "PERSONAL_LOAN_QUERY",
        "What factors affect personal loan interest rates?",
    )
    assert "General factors that affect interest rates" in classifier_instructions
    assert "exact/personalized interest rate" in classifier_instructions


def test_classifies_refusal_as_conversation() -> None:
    client = FakeAzureClient("CONVERSATION")

    classification = asyncio.run(
        chain.classify_customer_message(
            client,
            "deployment",
            "नहीं",
        )
    )

    assert classification == ("CONVERSATION", None)


def test_unrecognized_classifier_output_does_not_raise() -> None:
    client = FakeAzureClient("I can't determine a category for this message.")

    classification = asyncio.run(
        chain.classify_customer_message(client, "deployment", "Can you help me?")
    )

    assert classification == ("OTHER_QUERY", None)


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


def test_answer_allows_grounded_general_factors_but_blocks_personalized_decisions(
    monkeypatch,
) -> None:
    client = FakeAzureClient(
        "Interest rates depend on eligibility, credit profile, and lender policies."
    )
    monkeypatch.setattr(
        chain,
        "retrieve_context",
        lambda _query, top_k: [
            {
                "text": (
                    "The interest rate depends on customer eligibility, "
                    "credit profile and applicable lender policies."
                ),
                "score": 0.8,
            }
        ],
    )

    answer = asyncio.run(
        chain.answer_question(
            client,
            "deployment",
            "What does the interest rate depend on?",
            "What factors affect personal loan interest rates?",
        )
    )
    answer_instructions = client.calls[0]["messages"][0]["content"]

    assert answer == (
        "Interest rates depend on eligibility, credit profile, and lender policies."
    )
    assert "general factors about" in answer_instructions
    assert "Never give an exact or personalized rate" in answer_instructions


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
