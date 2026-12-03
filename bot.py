
import os
import asyncio

from dotenv import load_dotenv
from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer

from pipecat.frames.frames import (
    Frame,
    TranscriptionFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
    VADUserStartedSpeakingFrame,
    InterruptionFrame,
)

from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import (
    PipelineWorker,
    ProcessorUnusablePolicy,
)

from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.frame_processor import (
    FrameDirection,
    FrameProcessor,
)

from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.workers.runner import WorkerRunner

from pipecat.services.smallest.stt import SmallestSTTService
from pipecat.services.smallest.tts import SmallestTTSService

from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import (
    BaseTransport,
    TransportParams,
)

from intent import detect_intent, get_response


load_dotenv()

API_KEY = os.getenv("SMALLEST_API_KEY")

if not API_KEY:
    raise RuntimeError("SMALLEST_API_KEY is missing in .env")


GREETING = (
    "नमस्ते! मैं Bajaj Markets से बोल रहा हूँ। "
    "क्या आप personal loan लेने में interested हैं?"
)

FIRST_REPROMPT = (
    "Hello, क्या आप मेरी आवाज़ सुन पा रहे हैं? "
    "क्या आप personal loan में interested हैं?"
)

FINAL_REPROMPT = (
    "कोई बात नहीं। हम आपसे बाद में संपर्क करेंगे। धन्यवाद!"
)


class IntentProcessor(FrameProcessor):

    def __init__(self):
        super().__init__()

    async def say(self, text: str):
        logger.info(f"Bot response: {text}")

        await self.push_frame(TTSSpeakFrame(text))

    async def process_frame(
        self,
        frame: Frame,
        direction: FrameDirection
    ):
        await super().process_frame(frame, direction)

        if isinstance(frame, TranscriptionFrame):

            user_text = frame.text.strip()

            if user_text:
                logger.info(f"Customer said: {user_text}")

                intent = detect_intent(user_text)

                logger.info(f"Detected intent: {intent}")

                response = get_response(intent)

                await self.say(response)

        await self.push_frame(frame, direction)


class SilenceMonitor(FrameProcessor):

    def __init__(self, intent_processor):
        super().__init__()

        self.intent_processor = intent_processor
        self.silence_count = 0
        self.silence_task = None

    def cancel_silence_timer(self):

        if self.silence_task and not self.silence_task.done():
            self.silence_task.cancel()

        self.silence_task = None

    def start_silence_timer(self):

        self.cancel_silence_timer()

        if self.silence_count >= 2:
            return

        self.silence_task = asyncio.create_task(
            self.handle_silence()
        )

    async def handle_silence(self):

        try:
            await asyncio.sleep(5)

            self.silence_count += 1

            logger.warning(
                f"Customer silence detected: {self.silence_count}"
            )

            if self.silence_count == 1:

                await self.intent_processor.say(
                    FIRST_REPROMPT
                )

            elif self.silence_count == 2:

                await self.intent_processor.say(
                    FINAL_REPROMPT
                )

        except asyncio.CancelledError:
            pass

    async def process_frame(
        self,
        frame: Frame,
        direction: FrameDirection
    ):

        await super().process_frame(frame, direction)

        if isinstance(frame, TTSStoppedFrame):

            self.start_silence_timer()

        elif isinstance(frame, VADUserStartedSpeakingFrame):

            self.cancel_silence_timer()

            # Stop current bot speech when the customer interrupts.
            await self.push_frame(
                InterruptionFrame(),
                FrameDirection.UPSTREAM
            )

        elif isinstance(frame, TranscriptionFrame):

            if frame.text.strip():
                self.cancel_silence_timer()
                self.silence_count = 0

        await self.push_frame(frame, direction)


async def run_bot(
    transport: BaseTransport,
    runner_args: RunnerArguments
):

    logger.info("Starting Bajaj Markets Voice Bot")

    # 1. Smallest AI Speech-to-Text
    stt = SmallestSTTService(
        api_key=API_KEY,
        settings=SmallestSTTService.Settings(
            language=Language.HI,
        ),
    )

    # 2. Smallest AI Text-to-Speech
    tts = SmallestTTSService(
        api_key=API_KEY,
        output_format="pcm",
        settings=SmallestTTSService.Settings(
            model="lightning_v3.1_pro",
            voice="meher",
            language=Language.HI,
        ),
    )

    # 3. Voice Activity Detection
    vad = VADProcessor(
        vad_analyzer=SileroVADAnalyzer()
    )

    # 4. Custom processors
    intent_processor = IntentProcessor()

    silence_monitor = SilenceMonitor(
        intent_processor
    )

    # 5. Pipecat pipeline
    pipeline = Pipeline([
        transport.input(),
        vad,
        stt,
        intent_processor,
        tts,
        silence_monitor,
        transport.output(),
    ])

    worker = PipelineWorker(
        pipeline,
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )

    runner = WorkerRunner(
        handle_sigint=runner_args.handle_sigint
    )

    await runner.add_workers(worker)

    # Start conversation after browser connects
    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):

        logger.info("Customer connected")

        silence_monitor.silence_count = 0

        await intent_processor.say(GREETING)

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):

        logger.info("Customer disconnected")

        silence_monitor.cancel_silence_timer()

        await runner.cancel()

    await runner.run()


async def bot(runner_args: RunnerArguments):

    transport_params = {
        "webrtc": lambda: TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
        ),
    }

    transport = await create_transport(
        runner_args,
        transport_params,
    )

    await run_bot(transport, runner_args)


if __name__ == "__main__":

    from pipecat.runner.run import main

    main()
