"""Question classification and grounded answers from the loan knowledge base."""

from openai import AsyncAzureOpenAI

from rag.retriever import retrieve_context

NO_SUPPORTED_ANSWER = "NO_SUPPORTED_ANSWER"


async def classify_customer_message(
    client: AsyncAzureOpenAI,
    deployment: str,
    message: str,
) -> str | None:
    """Return an English search query for questions, or None for conversational turns."""
    result = await client.chat.completions.create(
        model=deployment,
        messages=[
            {
                "role": "system",
                "content": (
                    "Classify the customer's latest voice message. Return exactly "
                    "CONVERSATION for greetings, thanks, yes/no, refusals, interest "
                    "or disinterest statements, callback requests, and call endings. "
                    "For any request for information, explanation, or facts, return "
                    "QUESTION: followed by a concise English translation of the "
                    "question. Do not answer the question. If ambiguous, use QUESTION."
                ),
            },
            {"role": "user", "content": message},
        ],
        temperature=0,
        max_tokens=80,
    )
    classification = result.choices[0].message.content
    if not classification:
        raise RuntimeError("Question classification returned an empty response")

    classification = classification.strip()
    if classification.casefold() == "conversation":
        return None
    if classification.upper().startswith("QUESTION:"):
        search_query = classification[len("QUESTION:"):].strip()
        if search_query:
            return search_query
    raise RuntimeError("Question classification returned an invalid response")


async def answer_question(
    client: AsyncAzureOpenAI,
    deployment: str,
    question: str,
    search_query: str,
) -> str | None:
    """Answer only when the retrieved knowledge-base context supports an answer."""
    results = retrieve_context(search_query, top_k=3)
    if not results or results[0]["score"] <= 0:
        return None

    context = "\n\n".join(result["text"] for result in results)
    result = await client.chat.completions.create(
        model=deployment,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a personal-loan information assistant. Answer the "
                    "customer's question using only facts explicitly stated in the "
                    "retrieved context. If the context does not contain enough "
                    "information to answer, return exactly "
                    f"{NO_SUPPORTED_ANSWER}. Never infer rates, approval, eligibility "
                    "or other facts. Answer briefly in the same language as the "
                    "customer. Do not use markdown."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Retrieved knowledge-base context:\n{context}\n\n"
                    f"Customer question:\n{question}"
                ),
            },
        ],
        temperature=0,
        max_tokens=160,
    )
    answer = result.choices[0].message.content
    if not answer or not answer.strip():
        raise RuntimeError("Knowledge-base answer generation returned an empty response")
    answer = answer.strip()
    if answer == NO_SUPPORTED_ANSWER:
        return None
    return answer
