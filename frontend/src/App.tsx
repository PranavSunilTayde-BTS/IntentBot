import {
  useEffect,
  useRef,
  useState,
} from "react";
import { Headphones, LoaderCircle, Mic, MicOff, Phone, ShieldCheck, Sparkles, Volume2 } from "lucide-react";

type SessionState = "idle" | "requesting-mic" | "connecting" | "starting-assistant" | "connected" | "disconnecting" | "ended" | "error";
type Speaker = "You" | "Bajaj assistant";
type ChatRole = "user" | "assistant";
type Message = { id: number; speaker: Speaker; text: string };
type ChatTurn = { role: ChatRole; content: string };
type AssistantReply = {
  reply: string;
  out_of_context_count: number;
  end_call: boolean;
};
const TARGET_SAMPLE_RATE = 16000;
const SPEECH_RMS_THRESHOLD = 0.012;
const INTERRUPTION_RMS_THRESHOLD = 0.02;
const INTERRUPTION_NOISE_MULTIPLIER = 3;
const INTERRUPTION_MIN_SPEECH_SAMPLES = TARGET_SAMPLE_RATE * 0.5;
const INTERRUPTION_MAX_GAP_SAMPLES = TARGET_SAMPLE_RATE * 0.12;
const SILENCE_DURATION_SAMPLES = TARGET_SAMPLE_RATE * 0.8;
const MAX_UTTERANCE_SAMPLES = TARGET_SAMPLE_RATE * 20;

function closeWebSocket(socket: WebSocket | null, reason?: string) {
  if (!socket) return;

  const close = () => {
    if (socket.readyState === WebSocket.OPEN) {
      socket.close(1000, reason);
    }
  };

  if (socket.readyState === WebSocket.CONNECTING) {
    socket.addEventListener("open", close, { once: true });
  } else {
    close();
  }
}

const stateLabels: Record<SessionState, string> = {
  idle: "Ready when you are",
  "requesting-mic": "Waiting for microphone permission…",
  connecting: "Connecting securely…",
  "starting-assistant": "Starting the voice assistant…",
  connected: "You’re connected",
  disconnecting: "Ending conversation…",
  ended: "Conversation ended",
  error: "Connection needs attention",
};

function requestMicrophone(): Promise<MediaStream> {
  return new Promise((resolve, reject) => {
    let timedOut = false;
    const timer = window.setTimeout(() => {
      timedOut = true;
      reject(new Error("Microphone permission is still pending. Allow microphone access in your browser and try again."));
    }, 30000);

    navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: { ideal: true },
        noiseSuppression: { ideal: true },
        autoGainControl: { ideal: true },
      },
    }).then(
      (stream) => {
        window.clearTimeout(timer);
        if (timedOut) {
          stream.getTracks().forEach((track) => track.stop());
          return;
        }
        resolve(stream);
      },
      (error: unknown) => {
        window.clearTimeout(timer);
        if (!timedOut) reject(error);
      },
    );
  });
}

async function requestAssistantReply(
  messages: ChatTurn[],
  outOfContextCount = 0,
): Promise<AssistantReply> {
  const response = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      messages,
      out_of_context_count: outOfContextCount,
    }),
  });
  const result = (await response.json()) as Partial<AssistantReply> & { detail?: string };
  if (!response.ok) throw new Error(result.detail || "The Azure OpenAI request failed.");
  if (!result.reply) throw new Error("Azure OpenAI returned an empty reply.");
  return {
    reply: result.reply,
    out_of_context_count: result.out_of_context_count ?? outOfContextCount,
    end_call: result.end_call ?? false,
  };
}

async function requestAzureTranscription(audio: Uint8Array): Promise<string> {
  const body = new ArrayBuffer(audio.byteLength);
  new Uint8Array(body).set(audio);
  const response = await fetch("/api/transcribe", {
    method: "POST",
    headers: { "Content-Type": "application/octet-stream" },
    body,
  });
  const result = (await response.json()) as { text?: string; detail?: string };
  if (!response.ok) throw new Error(result.detail || "Azure Speech could not transcribe audio.");
  return result.text?.trim() || "";
}

function floatToPcm16(samples: Float32Array, sampleRate: number): Uint8Array {
  const ratio = sampleRate / TARGET_SAMPLE_RATE;
  const outputLength = Math.floor(samples.length / ratio);
  const output = new Uint8Array(outputLength * 2);
  const view = new DataView(output.buffer);

  for (let index = 0; index < outputLength; index += 1) {
    const start = Math.floor(index * ratio);
    const end = Math.max(start + 1, Math.floor((index + 1) * ratio));
    let total = 0;
    for (let sourceIndex = start; sourceIndex < Math.min(end, samples.length); sourceIndex += 1) {
      total += samples[sourceIndex];
    }
    const sample = total / Math.max(1, Math.min(end, samples.length) - start);
    const clipped = Math.max(-1, Math.min(1, sample));
    view.setInt16(index * 2, clipped < 0 ? clipped * 0x8000 : clipped * 0x7fff, true);
  }
  return output;
}
const TTS_SAMPLE_RATE = 24000;

function createTtsSocket(
  socketRef: React.MutableRefObject<WebSocket | null>,
  readyRef: React.MutableRefObject<Promise<void> | null>,
  playbackContextRef: React.MutableRefObject<AudioContext | null>,
  nextPlayTimeRef: React.MutableRefObject<number>,
  ttsSourcesRef: React.MutableRefObject<Set<AudioBufferSourceNode>>,
  assistantSpeakingRef: React.MutableRefObject<boolean>,
  readyCancelRef: React.MutableRefObject<(() => void) | null>,
  pendingSpeechRef: React.MutableRefObject<{
    resolve: () => void;
    reject: (error: Error) => void;
  } | null>,
): Promise<void> {

  if (socketRef.current?.readyState === WebSocket.OPEN && readyRef.current) {
    return readyRef.current;
  }

  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const socket = new WebSocket(
    protocol + "//" + window.location.host + "/ws/tts"
  );

  socket.binaryType = "arraybuffer";
  socketRef.current = socket;

  const readyPromise = new Promise<void>((resolve, reject) => {
    let readySettled = false;
    const cancelReady = () => {
      if (readySettled) return;
      readySettled = true;
      reject(new Error("TTS WebSocket connection was cancelled."));
    };
    readyCancelRef.current = cancelReady;

    socket.onmessage = (event: MessageEvent) => {
      if (socketRef.current !== socket) return;

      if (event.data instanceof ArrayBuffer) {
        if (!assistantSpeakingRef.current) return;
        const context = playbackContextRef.current;

        if (!context) return;

        // Azure sends mono, signed 16-bit PCM.
        const sampleCount = Math.floor(event.data.byteLength / 2);
        const view = new DataView(event.data);
        const samples = new Float32Array(sampleCount);

        for (let i = 0; i < sampleCount; i++) {
          samples[i] = view.getInt16(i * 2, true) / 32768;
        }

        const audioBuffer = context.createBuffer(
          1,
          sampleCount,
          TTS_SAMPLE_RATE
        );

        audioBuffer.copyToChannel(samples, 0);

        const source = context.createBufferSource();
        source.buffer = audioBuffer;
        source.connect(context.destination);
        ttsSourcesRef.current.add(source);
        source.onended = () => {
          ttsSourcesRef.current.delete(source);
          source.disconnect();
        };

        const startAt = Math.max(
          nextPlayTimeRef.current,
          context.currentTime + 0.25
        );

        source.start(startAt);
        nextPlayTimeRef.current = startAt + audioBuffer.duration;

        return;
      }

      const message = JSON.parse(event.data as string);

      if (message.type === "ready") {
        if (!readySettled) {
          readySettled = true;
          resolve();
        }
      }

      if (message.type === "done") {
        pendingSpeechRef.current?.resolve();
        pendingSpeechRef.current = null;
      }

      if (message.type === "error") {
        const error = new Error(message.message || "TTS failed");

        if (pendingSpeechRef.current) {
          pendingSpeechRef.current.reject(error);
          pendingSpeechRef.current = null;
        } else {
          reject(error);
        }
      }
    };

    socket.onerror = () => {
      if (socketRef.current !== socket) return;
      const error = new Error("TTS WebSocket connection failed.");

      if (pendingSpeechRef.current) {
        pendingSpeechRef.current.reject(error);
        pendingSpeechRef.current = null;
      }
      if (!readySettled) {
        readySettled = true;
        reject(error);
      }
    };

    socket.onclose = () => {
      if (socketRef.current !== socket) return;
      const error = new Error("TTS WebSocket disconnected.");

      if (!readySettled) {
        readySettled = true;
        reject(error);
      }
      if (pendingSpeechRef.current) {
        pendingSpeechRef.current.reject(error);
        pendingSpeechRef.current = null;
      }

      socketRef.current = null;
      readyRef.current = null;
      if (readyCancelRef.current === cancelReady) {
        readyCancelRef.current = null;
      }
    };
  });

  readyRef.current = readyPromise;
  return readyPromise;
}

export default function App() {
  const microphoneStreamRef = useRef<MediaStream | null>(null);
  const audioContextRef = useRef<AudioContext | null>(null);
  const audioSourceRef = useRef<MediaStreamAudioSourceNode | null>(null);
  const audioProcessorRef = useRef<ScriptProcessorNode | null>(null);
  const silentGainRef = useRef<GainNode | null>(null);
  const ttsSocketRef = useRef<WebSocket | null>(null);
  const ttsReadyRef = useRef<Promise<void> | null>(null);
  const playbackContextRef = useRef<AudioContext | null>(null);
  const nextPlayTimeRef = useRef(0);
  const ttsSourcesRef = useRef(new Set<AudioBufferSourceNode>());
  const assistantSpeakingRef = useRef(false);
  const readyCancelRef = useRef<(() => void) | null>(null);
  const interruptionCandidateChunksRef = useRef<Uint8Array[]>([]);
  const interruptionCandidateSamplesRef = useRef(0);
  const interruptionCandidateGapSamplesRef = useRef(0);
  const noiseFloorRef = useRef(0);
  const pendingSpeechRef = useRef<{
    resolve: () => void;
    reject: (error: Error) => void;
  } | null>(null);
  const utteranceChunksRef = useRef<Uint8Array[]>([]);
  const utteranceBytesRef = useRef(0);
  const utteranceSamplesRef = useRef(0);
  const silenceSamplesRef = useRef(0);
  const speechStartedRef = useRef(false);
  const conversationRef = useRef<ChatTurn[]>([]);
  const outOfContextCountRef = useRef(0);
  const activeRef = useRef(false);
  const mutedRef = useRef(false);
  const busyRef = useRef(false);
  const [sessionState, setSessionState] = useState<SessionState>("idle");
  const [muted, setMuted] = useState(false);
  const [errorText, setErrorText] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const silenceTimerRef = useRef<number | null>(null);
  const silencePromptCountRef = useRef(0);
  const silenceSessionIdRef = useRef("");

  const addMessage = (speaker: Speaker, text: string) => {
    const cleanText = text.trim();
    if (!cleanText) return;
    setMessages((current) => [...current, { id: Date.now() + Math.random(), speaker, text: cleanText }]);
  };

  const resetUtterance = () => {
    utteranceChunksRef.current = [];
    utteranceBytesRef.current = 0;
    utteranceSamplesRef.current = 0;
    silenceSamplesRef.current = 0;
    speechStartedRef.current = false;
    interruptionCandidateChunksRef.current = [];
    interruptionCandidateSamplesRef.current = 0;
    interruptionCandidateGapSamplesRef.current = 0;
  };
  const stopAssistantSpeech = () => {
    if (!assistantSpeakingRef.current) return;
    assistantSpeakingRef.current = false;
    busyRef.current = false;

    for (const source of ttsSourcesRef.current) {
      try {
        source.stop();
      } catch {
        // The source may have ended between scheduling and interruption.
      }
      source.disconnect();
    }
    ttsSourcesRef.current.clear();

    const playbackContext = playbackContextRef.current;
    nextPlayTimeRef.current = playbackContext?.currentTime ?? 0;
    pendingSpeechRef.current?.resolve();
    pendingSpeechRef.current = null;

    const socket = ttsSocketRef.current;
    if (socket?.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ type: "cancel" }));
    }
    ttsSocketRef.current = null;
    ttsReadyRef.current = null;
    readyCancelRef.current = null;
    closeWebSocket(socket, "Speech interrupted");
  };
  const speakAndResume = async (
  text: string,
  endCallAfterPlayback = false,
) => {
  try {
    await streamAzureSpeech(text);
    assistantSpeakingRef.current = false;

    if (endCallAfterPlayback) {
      disconnect(true);
    } else {
      busyRef.current = false;
    }
  } catch (error) {
    assistantSpeakingRef.current = false;
    if (!activeRef.current) return;
    setErrorText(
      error instanceof Error
        ? error.message
        : "Azure Speech could not play the response."
    );

    if (endCallAfterPlayback && activeRef.current) {
      disconnect(true);
    } else {
      busyRef.current = false;
    }
  }
};
  const streamAzureSpeech = async (text: string): Promise<void> => {
  if (!playbackContextRef.current) {
    playbackContextRef.current = new AudioContext();
  }

  const context = playbackContextRef.current;
  await context.resume();

  await createTtsSocket(
    ttsSocketRef,
    ttsReadyRef,
    playbackContextRef,
    nextPlayTimeRef,
    ttsSourcesRef,
    assistantSpeakingRef,
    readyCancelRef,
    pendingSpeechRef,
  );

  if (ttsSocketRef.current?.readyState !== WebSocket.OPEN) {
    throw new Error("TTS WebSocket is not connected.");
  }

  nextPlayTimeRef.current = context.currentTime + 0.25;
  assistantSpeakingRef.current = true;

  await new Promise<void>((resolve, reject) => {
    pendingSpeechRef.current = { resolve, reject };

    try {
      ttsSocketRef.current!.send(JSON.stringify({
        type: "speak",
        text,
      }));
    } catch (error) {
      pendingSpeechRef.current = null;
      reject(error instanceof Error ? error : new Error("Unable to send TTS request."));
    }
  });

  if (!assistantSpeakingRef.current) return;

  // Wait for the final scheduled audio chunk to finish playing.
  const remainingMs = Math.max(
    0,
    (nextPlayTimeRef.current - context.currentTime) * 1000,
  );

  if (remainingMs > 0) {
    await new Promise<void>((resolve) => {
      window.setTimeout(resolve, remainingMs);
    });
  }
};

  const processUtterance = async (audio: Uint8Array) => {
    if (!activeRef.current || mutedRef.current || busyRef.current) return;
    busyRef.current = true;
    setErrorText("");

    try {
      const cleanText = await requestAzureTranscription(audio);
      if (!activeRef.current) return;
      if (!cleanText) {
        setErrorText("I couldn't hear that clearly. Please speak a little closer to the microphone and try again.");
        busyRef.current = false;
        if (activeRef.current) {
          startSilenceTimer();
        }
        return;
      }
      clearSilenceTimer();
      silencePromptCountRef.current = 0;
      await resetSilenceSession(silenceSessionIdRef.current);
      addMessage("You", cleanText);
      conversationRef.current = [...conversationRef.current, { role: "user", content: cleanText }];
      const assistantReply = await requestAssistantReply(
        conversationRef.current,
        outOfContextCountRef.current,
      );
      if (!activeRef.current) return;
      outOfContextCountRef.current = assistantReply.out_of_context_count;
      conversationRef.current = [
        ...conversationRef.current,
        { role: "assistant", content: assistantReply.reply },
      ];
      addMessage("Bajaj assistant", assistantReply.reply);
      await speakAndResume(assistantReply.reply, assistantReply.end_call);
      if (!assistantReply.end_call && activeRef.current) {
        startSilenceTimer();
      }
    } catch (error) {
      busyRef.current = false;
      if (activeRef.current) {
        setErrorText(error instanceof Error ? error.message : "Unable to process the voice response.");
      }
    }
  };

  const startMicrophoneCapture = async (stream: MediaStream) => {
    const audioContext = new AudioContext();
    audioContextRef.current = audioContext;
    await audioContext.resume();

    const source = audioContext.createMediaStreamSource(stream);
    const processor = audioContext.createScriptProcessor(4096, 1, 1);
    const silentGain = audioContext.createGain();
    silentGain.gain.value = 0;

    processor.onaudioprocess = (event) => {
      if (!activeRef.current || mutedRef.current) {
        resetUtterance();
        return;
      }

      const samples = event.inputBuffer.getChannelData(0);
      let sumSquares = 0;
      for (let index = 0; index < samples.length; index += 1) {
        sumSquares += samples[index] * samples[index];
      }
      const rms = Math.sqrt(sumSquares / samples.length);
      let alreadyCaptured = false;
      const pcmSampleCount = Math.floor(
        samples.length / (audioContext.sampleRate / TARGET_SAMPLE_RATE),
      );
      const speechThreshold = Math.max(
        SPEECH_RMS_THRESHOLD,
        noiseFloorRef.current * INTERRUPTION_NOISE_MULTIPLIER,
      );

      if (assistantSpeakingRef.current && !speechStartedRef.current) {
        let zeroCrossings = 0;
        for (let index = 1; index < samples.length; index += 1) {
          if ((samples[index - 1] < 0 && samples[index] >= 0) ||
              (samples[index - 1] >= 0 && samples[index] < 0)) {
            zeroCrossings += 1;
          }
        }
        const crossingRate = zeroCrossings / samples.length;
        const interruptionThreshold = Math.max(
          INTERRUPTION_RMS_THRESHOLD,
          noiseFloorRef.current * INTERRUPTION_NOISE_MULTIPLIER,
        );
        const interruptionVoiced =
          rms >= interruptionThreshold &&
          crossingRate >= 0.005 &&
          crossingRate <= 0.35;

        if (interruptionVoiced) {
          const pcm = floatToPcm16(samples, audioContext.sampleRate);
          if (pcm.length) {
            interruptionCandidateChunksRef.current.push(pcm);
            interruptionCandidateSamplesRef.current += pcm.length / 2;
          }
          interruptionCandidateGapSamplesRef.current = 0;
          if (interruptionCandidateSamplesRef.current < INTERRUPTION_MIN_SPEECH_SAMPLES) {
            return;
          }

          utteranceChunksRef.current = interruptionCandidateChunksRef.current;
          utteranceBytesRef.current = utteranceChunksRef.current.reduce(
            (total, chunk) => total + chunk.length,
            0,
          );
          utteranceSamplesRef.current = interruptionCandidateSamplesRef.current;
          interruptionCandidateChunksRef.current = [];
          interruptionCandidateSamplesRef.current = 0;
          interruptionCandidateGapSamplesRef.current = 0;
          speechStartedRef.current = true;
          stopAssistantSpeech();
          alreadyCaptured = true;
        } else {
          if (interruptionCandidateSamplesRef.current === 0) return;
          interruptionCandidateGapSamplesRef.current += pcmSampleCount;
          if (
            interruptionCandidateGapSamplesRef.current >
            INTERRUPTION_MAX_GAP_SAMPLES
          ) {
            interruptionCandidateChunksRef.current = [];
            interruptionCandidateSamplesRef.current = 0;
            interruptionCandidateGapSamplesRef.current = 0;
            return;
          }
        }
      } else if (busyRef.current && !speechStartedRef.current) {
        resetUtterance();
        return;
      }

      const voiced = rms >= speechThreshold;
      if (
        !assistantSpeakingRef.current &&
        !speechStartedRef.current &&
        !busyRef.current &&
        !voiced
      ) {
        const noiseFloor = noiseFloorRef.current;
        noiseFloorRef.current = noiseFloor === 0
          ? rms
          : noiseFloor * 0.95 + rms * 0.05;
      }
      if (!voiced && !speechStartedRef.current) return;

      if (!alreadyCaptured) {
        speechStartedRef.current = true;
        const pcm = floatToPcm16(samples, audioContext.sampleRate);
        if (pcm.length) {
          utteranceChunksRef.current.push(pcm);
          utteranceBytesRef.current += pcm.length;
          utteranceSamplesRef.current += pcm.length / 2;
        }
      }
      silenceSamplesRef.current = voiced
        ? 0
        : silenceSamplesRef.current + pcmSampleCount;

      if (
        silenceSamplesRef.current >= SILENCE_DURATION_SAMPLES ||
        utteranceSamplesRef.current >= MAX_UTTERANCE_SAMPLES
      ) {
        const totalBytes = utteranceBytesRef.current;
        const utterance = new Uint8Array(totalBytes);
        let offset = 0;
        for (const chunk of utteranceChunksRef.current) {
          utterance.set(chunk, offset);
          offset += chunk.length;
        }
        resetUtterance();
        if (utterance.length >= TARGET_SAMPLE_RATE * 2 * 0.25) {
          void processUtterance(utterance);
        }
      }
    };

    source.connect(processor);
    processor.connect(silentGain);
    silentGain.connect(audioContext.destination);
    microphoneStreamRef.current = stream;
    audioSourceRef.current = source;
    audioProcessorRef.current = processor;
    silentGainRef.current = silentGain;
  };

  const stopMicrophoneCapture = () => {
    if (audioProcessorRef.current) {
      audioProcessorRef.current.onaudioprocess = null;
      audioProcessorRef.current.disconnect();
      audioProcessorRef.current = null;
    }
    audioSourceRef.current?.disconnect();
    audioSourceRef.current = null;
    silentGainRef.current?.disconnect();
    silentGainRef.current = null;
    microphoneStreamRef.current?.getTracks().forEach((track) => track.stop());
    microphoneStreamRef.current = null;
    noiseFloorRef.current = 0;
    if (audioContextRef.current && audioContextRef.current.state !== "closed") {
      void audioContextRef.current.close();
    }
    audioContextRef.current = null;
    resetUtterance();
  };

  const connect = async () => {
    setSessionState("requesting-mic");
    setErrorText("");
    setMessages([]);
    conversationRef.current = [];
    outOfContextCountRef.current = 0;
    silencePromptCountRef.current = 0;
    silenceSessionIdRef.current = typeof crypto.randomUUID === "function"
      ? crypto.randomUUID()
      : `${Date.now()}-${Math.random()}`;
    setMuted(false);
    mutedRef.current = false;
    busyRef.current = true;

    try {
      if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
        throw new Error("Microphone access requires localhost or a secure HTTPS connection.");
      }

      const microphoneStream = await requestMicrophone();
      microphoneStreamRef.current = microphoneStream;
      activeRef.current = true;
      await startMicrophoneCapture(microphoneStream);
      setSessionState("starting-assistant");

      const greeting = await requestAssistantReply([], 0);
      if (!activeRef.current) return;
      conversationRef.current = [{ role: "assistant", content: greeting.reply }];
      addMessage("Bajaj assistant", greeting.reply);
      setSessionState("connected");
      void (async () => {
        await speakAndResume(greeting.reply);
        startSilenceTimer();
      })();
    } catch (error) {
      activeRef.current = false;
      busyRef.current = false;
      stopMicrophoneCapture();
      setSessionState("error");
      setErrorText(error instanceof Error ? error.message : "Unable to start the voice session.");
    }
  };

  const disconnect = (conversationEnded = false) => {
    activeRef.current = false;
    busyRef.current = false;
    assistantSpeakingRef.current = false;
    readyCancelRef.current?.();
    readyCancelRef.current = null;
    pendingSpeechRef.current?.resolve();
    pendingSpeechRef.current = null;
    for (const source of ttsSourcesRef.current) {
      try {
        source.stop();
      } catch {
        // The source may have ended between scheduling and disconnect.
      }
      source.disconnect();
    }
    ttsSourcesRef.current.clear();
    if (ttsSocketRef.current?.readyState === WebSocket.OPEN) {
      ttsSocketRef.current.send(JSON.stringify({ type: "cancel" }));
    }
    closeWebSocket(ttsSocketRef.current);
    ttsSocketRef.current = null;
    ttsReadyRef.current = null;
    stopMicrophoneCapture();
    clearSilenceTimer();
    void endSilenceSession(silenceSessionIdRef.current);

    if (
      playbackContextRef.current &&
      playbackContextRef.current.state !== "closed"
    ) {
      void playbackContextRef.current.close();
    }

    playbackContextRef.current = null;
    nextPlayTimeRef.current = 0;
    setErrorText("");
    setSessionState(conversationEnded ? "ended" : "idle");
  };

  const toggleMute = () => {
    const nextMuted = !muted;
    setMuted(nextMuted);
    mutedRef.current = nextMuted;
    microphoneStreamRef.current?.getAudioTracks().forEach((track) => {
      track.enabled = !nextMuted;
    });
    if (nextMuted) {
      resetUtterance();
      clearSilenceTimer();
    } else {
      startSilenceTimer();
    }
  };

  const clearSilenceTimer = () => {
    if (silenceTimerRef.current !== null) {
      window.clearTimeout(silenceTimerRef.current);
      silenceTimerRef.current = null;
    }
  };

  const startSilenceTimer = () => {
    clearSilenceTimer();
    if (!activeRef.current || mutedRef.current) return;

    silenceTimerRef.current = window.setTimeout(() => {
      void (async () => {
        if (!activeRef.current || mutedRef.current) return;

        if (busyRef.current || assistantSpeakingRef.current) {
          startSilenceTimer();
          return;
        }

        try {
          busyRef.current = true;
          const result = await requestSilenceCheck(silenceSessionIdRef.current);
          silencePromptCountRef.current = result.silence_prompt_count;
          addMessage("Bajaj assistant", result.reply);

          if (result.end_call) {
            await speakAndResume(result.reply, true);
            return;
          }

          await speakAndResume(result.reply, false);
          busyRef.current = false;
          if (activeRef.current) {
            startSilenceTimer();
          }
        } catch (error) {
          busyRef.current = false;
          if (!activeRef.current) return;
          setErrorText(error instanceof Error ? error.message : "Unable to check call inactivity.");
          startSilenceTimer();
        }
      })();
    }, 8000);
  };

  useEffect(() => () => {
    activeRef.current = false;
    clearSilenceTimer();
    void endSilenceSession(silenceSessionIdRef.current);
    assistantSpeakingRef.current = false;
    readyCancelRef.current?.();
    readyCancelRef.current = null;
    stopMicrophoneCapture();
    if (ttsSocketRef.current?.readyState === WebSocket.OPEN) {
      ttsSocketRef.current.send(JSON.stringify({ type: "cancel" }));
    }
    closeWebSocket(ttsSocketRef.current);
    ttsSocketRef.current = null;
    ttsReadyRef.current = null;
    pendingSpeechRef.current = null;
    for (const source of ttsSourcesRef.current) {
      try {
        source.stop();
      } catch {
        // The source may have ended during cleanup.
      }
      source.disconnect();
    }
    ttsSourcesRef.current.clear();

    if (
      playbackContextRef.current &&
      playbackContextRef.current.state !== "closed"
    ) {
      void playbackContextRef.current.close();
    }

    playbackContextRef.current = null;
  }, []);

  const active = sessionState === "connected";
  const busy = sessionState === "requesting-mic" || sessionState === "connecting" || sessionState === "starting-assistant" || sessionState === "disconnecting";

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="Bajaj Markets home">
          <img className="brand-logo" src="/Bajaj_Markets_Logo_Digital_1_ccb3a5e0a2.png" alt="Bajaj Markets" />
        </a>
        <div className="secure-label"><ShieldCheck size={16} /> Private voice session</div>
      </header>

      <section className="layout">
        <div className="intro">
          <div className="eyebrow"><Sparkles size={15} /> PERSONAL LOAN ENQUIRY</div>
          <h1>A conversation,<br /><span>at your pace.</span></h1>
          <p className="intro-copy">Have a quick conversation with our assistant. Ask questions, explore your options, or simply let us know if now isn’t the right time.</p>
          <div className="trust-note"><ShieldCheck size={18} /><span>No pressure. No invented offers. Just helpful answers.</span></div>
        </div>

        <section className="call-card" aria-label="Voice assistant controls">
          <div className="card-heading">
            <div className="assistant-avatar"><Headphones size={27} strokeWidth={1.7} /></div>
            <div><p className="assistant-kicker">BAJAJ MARKETS</p><h2>Personal loan assistant</h2></div>
          </div>

          <div className={`voice-orb ${active ? "is-active" : ""} ${busy ? "is-loading" : ""}`} aria-hidden="true">
            <div className="orb-ring ring-one" /><div className="orb-ring ring-two" />
            <div className="orb-core">{busy ? <LoaderCircle className="spinner" size={34} /> : active ? <Volume2 size={32} /> : <Mic size={32} />}</div>
          </div>
          <div className="connection-state" aria-live="polite">
            <span className={`status-dot ${active ? "online" : sessionState === "error" ? "failed" : ""}`} />
            <span>{stateLabels[sessionState]}</span>
          </div>
          <p className="call-hint">{active ? "Speak naturally in Hindi, English, or Hinglish." : sessionState === "requesting-mic" ? "Allow microphone access in the browser permission prompt." : sessionState === "starting-assistant" ? "Connecting to Azure OpenAI and preparing the greeting." : sessionState === "ended" ? "This conversation has ended. You can start a new one whenever you’re ready." : "Tap below to begin. Your browser will ask for microphone access."}</p>

          {errorText && <p className="error-message" role="alert">{errorText}</p>}

          <div className="call-actions">
            {active ? (
              <>
                <button className={`control-button ${muted ? "muted" : ""}`} onClick={toggleMute} aria-label={muted ? "Unmute microphone" : "Mute microphone"}>
                  {muted ? <MicOff size={20} /> : <Mic size={20} />}
                </button>
                <button className="hangup-button" onClick={() => disconnect()}><Phone size={19} /> End conversation</button>
              </>
            ) : (
              <button className="start-button" disabled={busy} onClick={() => void connect()}>
                {busy ? <LoaderCircle className="spinner" size={19} /> : <Phone size={19} />}
                {busy ? "Connecting" : "Start conversation"}
              </button>
            )}
          </div>
          <p className="privacy-copy">Microphone audio is processed by Azure Speech; transcripts are sent to Azure OpenAI. Service keys stay on the server.</p>
        </section>

        <section className="transcript-card" aria-label="Conversation transcript">
          <div className="transcript-heading"><div><span className="section-label">LIVE NOTES</span><h2>Conversation</h2></div><span className="live-pill"><span /> LIVE</span></div>
          <div className="transcript-content" aria-live="polite" aria-relevant="additions">
            {messages.length === 0 ? (
              <div className="empty-transcript"><span className="empty-icon"><Volume2 size={19} /></span><p>Your conversation will appear here</p><span>Start speaking whenever you’re ready.</span></div>
            ) : messages.map((message) => (
              <article className={`message ${message.speaker === "You" ? "from-user" : "from-assistant"}`} key={message.id}>
                <span>{message.speaker}</span><p>{message.text}</p>
              </article>
            ))}
          </div>
          <div className="transcript-footer">Transcript is shown for convenience and may not be exact.</div>
        </section>
      </section>
      <footer className="footer"><span>© Bajaj Markets</span><span>For information only · Subject to eligibility and applicable terms</span></footer>
    </main>
  );
}

async function requestSilenceCheck(sessionId: string): Promise<{
  reply: string;
  silence_prompt_count: number;
  end_call: boolean;
}> {
  const response = await fetch("/api/silence/check", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId }),
  });
  if (!response.ok) throw new Error("Unable to check call inactivity.");
  return response.json();
}

async function resetSilenceSession(sessionId: string): Promise<void> {
  if (!sessionId) return;
  await fetch("/api/silence/reset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId }),
  });
}

async function endSilenceSession(sessionId: string): Promise<void> {
  if (!sessionId) return;
  await fetch("/api/silence/end", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId }),
  });
}
