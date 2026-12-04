import os

from openai import OpenAI
from dotenv import load_dotenv

from rag.retriever import retrieve_context


load_dotenv()

client = AzureOpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
)

LLM_MODEL = os.getenv("AZURE_OPENAI_DEPLOYMENT")


def answer_question(question: str) -> str:

    # Retrieve relevant context from FAISS
    results = retrieve_context(question, top_k=3)

    if not results:
        return "Sorry, I don't have that information available."

    context = "\n\n".join(
        result["text"] for result in results
    )

    # Generate answer using OpenAI
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": """
                You are a personal loan voicebot.

                Answer customer questions using only the
                information provided in the retrieved context.

                Rules:
                1. Do not invent loan-related information.
                2. If the answer is not in the context,
                   say that you don't have that information.
                3. Keep answers short and conversational.
                4. Respond in the same language as the customer.
                5. Support Hindi, English and Hinglish.
                """
            },
            {
                "role": "user",
                "content": f"""
                Retrieved Context:
                {context}

                Customer Question:
                {question}

                Answer:
                """
            }
        ],
        temperature=0.2
    )

    return response.choices[0].message.content or ""


if __name__ == "__main__":

    question = "Personal loan ke liye kaunse documents chahiye?"

    answer = answer_question(question)

    print("\nBot:", answer)