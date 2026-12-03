"""Construction and lifecycle of one Pipecat pipeline per WebRTC session."""

from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.stt import OpenAISTTService
from pipecat.services.openai.tts import OpenAITTSService
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import BaseTransport, TransportParams

from app.config import Settings
from app.prompts import SYSTEM_PROMPT


async def run_pipeline(
    transport: BaseTransport,
    runner_args: RunnerArguments,
    settings: Settings,
) -> None:
    """Run the speech pipeline for a single connected browser client."""
    stt = OpenAISTTService(
        api_key=settings.openai_api_key,
        settings=OpenAISTTService.Settings(language=Language.HI),
    )
    llm = OpenAILLMService(
        api_key=settings.openai_api_key,
        settings=OpenAILLMService.Settings(
            model=settings.openai_model,
            system_instruction=SYSTEM_PROMPT,
            temperature=0.3,
            max_completion_tokens=120,
        ),
    )
    tts = OpenAITTSService(
        api_key=settings.openai_api_key,
        settings=OpenAITTSService.Settings(
            model="gpt-4o-mini-tts",
            voice="nova",
            language=Language.HI,
            instructions="Speak clearly and naturally in Hindi-English Hinglish, in a warm conversational voice.",
        ),
    )

    context = LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
    )
    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            user_aggregator,
            llm,
            tts,
            transport.output(),
            assistant_aggregator,
        ]
    )
    task = PipelineTask(
        pipeline,
        params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
    )
    runner = PipelineRunner(
        handle_sigint=runner_args.handle_sigint,
        handle_sigterm=runner_args.handle_sigterm,
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(_transport, _client) -> None:
        logger.info("WebRTC media connected; starting assistant greeting")
        context.add_message(
            {
                "role": "user",
                "content": "Start the Bajaj Markets loan enquiry conversation.",
            }
        )
        await task.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(_transport, _client) -> None:
        logger.info("Voice session disconnected")
        await runner.cancel()

    @transport.event_handler("on_app_message")
    async def on_app_message(_transport, message, _sender) -> None:
        if isinstance(message, dict) and message.get("type") == "client-ready":
            logger.info("Browser sent RTVI client-ready")

    @task.event_handler("on_pipeline_started")
    async def on_pipeline_started(_task, _frame) -> None:
        logger.info("Pipecat voice pipeline started")

    @task.event_handler("on_pipeline_error")
    async def on_pipeline_error(_task, frame) -> None:
        logger.error("Pipecat pipeline error: {}", getattr(frame, "error", frame))

    @task.rtvi.event_handler("on_client_ready")
    async def on_rtvi_client_ready(_rtvi) -> None:
        logger.info("Pipecat received RTVI client-ready; sending bot-ready")

    logger.info("Running Pipecat voice pipeline")
    await runner.run(task)


async def run_bot(runner_args: RunnerArguments, settings: Settings) -> None:
    """Create the configured transport and run the voice pipeline."""
    transport = await create_transport(
        runner_args,
        {
            "webrtc": lambda: TransportParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
            )
        },
    )
    await run_pipeline(transport, runner_args, settings)
