"""Question classification and grounded answers from the loan knowledge base."""

from openai import AsyncAzureOpenAI

from rag.retriever import retrieve_context

NO_SUPPORTED_ANSWER = "NO_SUPPORTED_ANSWER"




async def classify_customer_message(
    client: AsyncAzureOpenAI,
    deployment: str,
    message: str,
) -> tuple[str, str | None]:

    result = await client.chat.completions.create(
        model=deployment,
        messages=[
            {
                "role": "system",
                "content": """
Classify the customer's latest message into exactly one category.

1. CONVERSATION:
Greetings, thanks, yes/no, interest or disinterest,
callback requests, and call endings.

2. PERSONAL_LOAN_QUERY:
Questions specifically asking for general information
about personal loans, such as:
- Meaning or definition of a personal loan
- Purpose and features of personal loans
- General loan process
- Documents required
- Loan terminology and concepts

Return:
PERSONAL_LOAN_QUERY: followed by a concise English
translation of the question.

3. OTHER_QUERY:
Questions about interest rates, eligibility, approval,
credit score, loan offers, customer-specific financial
details, or topics unrelated to general personal-loan
information.

Return exactly OTHER_QUERY.

Do not answer the customer's question.
If unsure whether it is a general personal-loan question
or a restricted financial question, return OTHER_QUERY.
"""
            },
            {"role": "user", "content": message},
        ],
        temperature=0,
        max_tokens=100,
    )

    classification = result.choices[0].message.content

    if not classification:
        raise RuntimeError("Classification returned an empty response")

    classification = classification.strip()

    if classification.casefold() == "conversation":
        return "CONVERSATION", None

    if classification.casefold() == "other_query":
        return "OTHER_QUERY", None

    prefix, separator, search_query = classification.partition(":")

    if prefix.strip().casefold() == "personal_loan_query" and separator:
        search_query = search_query.strip()

        if search_query:
            return "PERSONAL_LOAN_QUERY", search_query

    raise RuntimeError("Invalid classification response")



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
