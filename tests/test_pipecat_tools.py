import asyncio

from pipecat.frames.frames import EndFrame, LLMContextFrame

from app.config import Settings
from rag import pipecat_tools


def test_knowledge_search_is_invoked_as_a_pipecat_function(monkeypatch) -> None:
    calls = {}

    class FakeAzureLLM:
        class Settings:
            def __init__(self, **kwargs) -> None:
                self.__dict__.update(kwargs)

        def __init__(self, **kwargs) -> None:
            calls["llm"] = kwargs

        def register_function(self, name, handler, **kwargs) -> None:
            calls["function"] = (name, handler, kwargs)

    class FakePipeline:
        def __init__(self, processors) -> None:
            self.processors = processors

    class FakeTask:
        def __init__(self, pipeline, **_kwargs) -> None:
            self.pipeline = pipeline
            self.handlers = {}
            self.stopped = asyncio.Event()

        def event_handler(self, event_name):
            def register(handler):
                self.handlers[event_name] = handler
                return handler
            return register

        async def queue_frame(self, frame) -> None:
            if isinstance(frame, LLMContextFrame):
                context = frame.context
                calls["context"] = context
                name, handler, _kwargs = calls["function"]
                async def result_callback(result, *, properties=None):
                    calls["tool_result"] = result
                    calls["result_properties"] = properties

                from pipecat.services.llm_service import FunctionCallParams

                await handler(
                    FunctionCallParams(
                        function_name=name,
                        tool_call_id="test-call",
                        arguments={"query": "personal loan documents"},
                        llm=self.pipeline.processors[0],
                        context=context,
                        result_callback=result_callback,
                    )
                )
            elif isinstance(frame, EndFrame):
                self.stopped.set()

    class FakeRunner:
        def __init__(self, **_kwargs) -> None:
            pass

        async def run(self, task) -> None:
            await task.handlers["on_pipeline_started"](task, None)
            await task.stopped.wait()

    expected_results = [
        {
            "text": "Personal loan documents.",
            "source": "personal_loan.md",
            "score": 0.8,
        }
    ]

    def retrieve(query, top_k):
        calls["retrieval"] = (query, top_k)
        return expected_results

    monkeypatch.setattr(pipecat_tools, "AzureLLMService", FakeAzureLLM)
    monkeypatch.setattr(pipecat_tools, "Pipeline", FakePipeline)
    monkeypatch.setattr(pipecat_tools, "PipelineTask", FakeTask)
    monkeypatch.setattr(pipecat_tools, "PipelineRunner", FakeRunner)
    monkeypatch.setattr(pipecat_tools, "retrieve_context", retrieve)

    settings = Settings(
        openai_api_key="test-key",
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-4o-mini",
    )
    results = asyncio.run(
        pipecat_tools.search_personal_loan_knowledge(
            settings,
            "What documents are required for a personal loan?",
        )
    )

    function_name, _handler, _kwargs = calls["function"]
    assert function_name == "search_personal_loan_knowledge"
    assert calls["context"].tool_choice == "required"
    assert calls["retrieval"] == ("personal loan documents", 3)
    assert calls["tool_result"] == {"documents": expected_results}
    assert calls["result_properties"].run_llm is False
    assert results == expected_results
