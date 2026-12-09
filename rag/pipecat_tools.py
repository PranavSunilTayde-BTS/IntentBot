"""Pipecat function tools used by the personal-loan knowledge flow."""

import asyncio

from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import EndFrame, FunctionCallResultProperties, LLMContextFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.azure.llm import AzureLLMService
from pipecat.services.llm_service import FunctionCallParams

from app.config import Settings
from rag.retriever import retrieve_context


async def search_personal_loan_knowledge(
    settings: Settings,
    query: str,
) -> list[dict[str, str | float]]:
    """Run the knowledge-base search through a Pipecat Azure LLM function call."""
    function_name = "search_personal_loan_knowledge"
    function_schema = FunctionSchema(
        name=function_name,
        description=(
            "Search the approved personal-loan knowledge base for facts that "
            "can answer the customer's question."
        ),
        properties={
            "query": {
                "type": "string",
                "description": "A concise search query for the customer's question.",
            }
        },
        required=["query"],
    )
    results: list[dict[str, str | float]] = []
    tool_called = asyncio.Event()

    llm = AzureLLMService(
        api_key=settings.azure_openai_api_key,
        endpoint=settings.azure_openai_endpoint,
        api_version=settings.azure_openai_api_version,
        settings=AzureLLMService.Settings(
            model=settings.azure_openai_deployment,
            temperature=0,
            max_tokens=64,
        ),
    )

    async def search_tool(params: FunctionCallParams) -> None:
        tool_query = str(params.arguments.get("query", "")).strip()
        if not tool_query:
            raise ValueError("Pipecat knowledge search received an empty query")

        found = await asyncio.to_thread(retrieve_context, tool_query, 3)
        results.extend(found)
        await params.result_callback(
            {"documents": found},
            properties=FunctionCallResultProperties(run_llm=False),
        )
        tool_called.set()

    llm.register_function(function_name, search_tool, timeout_secs=20)
    context = LLMContext(
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a retrieval router. Call the provided personal-loan "
                    "knowledge search function exactly once for the user's query. "
                    "Do not answer the user."
                ),
            },
            {"role": "user", "content": query},
        ],
        tools=ToolsSchema(standard_tools=[function_schema]),
        tool_choice="required",
    )
    task = PipelineTask(
        Pipeline([llm]),
        params=PipelineParams(
            enable_metrics=False,
            enable_usage_metrics=False,
        ),
        enable_rtvi=False,
        enable_turn_tracking=False,
        idle_timeout_secs=None,
    )
    runner = PipelineRunner(handle_sigint=False, handle_sigterm=False)
    started = asyncio.Event()

    @task.event_handler("on_pipeline_started")
    async def on_pipeline_started(_task, _frame) -> None:
        started.set()

    runner_task = asyncio.create_task(runner.run(task))
    try:
        await asyncio.wait_for(started.wait(), timeout=10)
        await task.queue_frame(LLMContextFrame(context))
        await asyncio.wait_for(tool_called.wait(), timeout=25)
    finally:
        if not runner_task.done():
            await task.queue_frame(EndFrame())
            try:
                await asyncio.wait_for(runner_task, timeout=5)
            except asyncio.TimeoutError:
                await task.cancel(reason="Pipecat knowledge search completed")
                runner_task.cancel()
                await asyncio.gather(runner_task, return_exceptions=True)

    return results
