
import os

from dotenv import load_dotenv
from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer

from pipecat.frames.frames import LLMRunFrame

from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import (
    PipelineParams,
    PipelineWorker,
    ProcessorUnusablePolicy,
)

from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)

from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.runner.run import main

from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.smallest.stt import SmallestSTTService
from pipecat.services.smallest.tts import SmallestTTSService

from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import (
    BaseTransport,
    TransportParams,
)

from pipecat.workers.runner import WorkerRunner


load_dotenv(override=True)

SMALLEST_API_KEY = os.getenv("SMALLEST_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not SMALLEST_API_KEY or not OPENAI_API_KEY:
    raise RuntimeError("Missing API keys in .env")


SYSTEM_PROMPT = """
You are a professional and friendly outbound voice assistant
calling from Bajaj Markets.

Your task is to understand whether the customer is interested
in a personal loan.

Speak naturally in Hinglish (Hindi + English).

Keep every response short, conversational and suitable for
a real-time phone conversation.

Start the conversation by saying:

Hello! Main Bajaj Markets se bol raha hoon.
Kya aap personal loan lene mein interested hain?

Understand the customer's intent from the full conversation.

Possible intents:

1. INTERESTED
2. NOT_INTERESTED
3. NEED_MORE_INFO
4. CALLBACK_REQUESTED
5. QUERY
6. UNKNOWN

Conversation rules:

- If interested, acknowledge their interest.
- If not interested, politely close the conversation.
- If they ask for more information, respond appropriately.
- If they request a callback, acknowledge their request.
- If they ask about interest rates or eligibility, do not
  invent any financial information. Say that the team can
  explain the available details.
- If their response is unclear, ask them to repeat.
- Never pressure the customer.
- Do not repeatedly pitch the loan.
- Never invent loan offers, eligibility or interest rates.

Your responses will be converted into speech.
Do not use markdown, emojis or bullet points.
Keep responses concise and natural.
"""


async def run_bot(
    transport: BaseTransport,
    runner_args: RunnerArguments,
):

    logger.info("Starting Bajaj Markets AI Voicebot")

    # 1. Smallest AI STT
    stt = SmallestSTTService(
        api_key=SMALLEST_API_KEY,
        settings=SmallestSTTService.Settings(
            language=Language.HI,
        ),
    )

    # 2. OpenAI LLM
    llm = OpenAILLMService(
        api_key=OPENAI_API_KEY,
        settings=OpenAILLMService.Settings(
            model="gpt-4.1-mini",
            system_instruction=SYSTEM_PROMPT,
            temperature=0.3,
            max_completion_tokens=120,
        ),
    )

    # 3. Smallest AI TTS
    tts = SmallestTTSService(
        api_key=SMALLEST_API_KEY,
        output_format="pcm",
        settings=SmallestTTSService.Settings(
            model="lightning_v3.1_pro",
            voice="meher",
            language=Language.HI,
        ),
    )

    # 4. Conversation context
    context = LLMContext()

    user_aggregator, assistant_aggregator = (
        LLMContextAggregatorPair(
            context,
            user_params=LLMUserAggregatorParams(
                vad_analyzer=SileroVADAnalyzer()
            ),
        )
    )

    # 5. Pipeline
    pipeline = Pipeline([
        transport.input(),

        stt,

        user_aggregator,

        llm,

        tts,

        transport.output(),

        assistant_aggregator,
    ])

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )

    runner = WorkerRunner(
        handle_sigint=runner_args.handle_sigint
    )

    await runner.add_workers(worker)

    # 6. Start conversation
    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):

        logger.info("Customer connected")

        context.add_message({
            "role": "user",
            "content": "Start the Bajaj Markets loan enquiry conversation."
        })

        await worker.queue_frames([
            LLMRunFrame()
        ])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):

        logger.info("Customer disconnected")

        await runner.cancel()

    await runner.run()


async def bot(runner_args: RunnerArguments):

    transport = await create_transport(
        runner_args,
        {
            "webrtc": lambda: TransportParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
            )
        },
    )

    await run_bot(transport, runner_args)


if __name__ == "__main__":
    main()
