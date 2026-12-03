import { useEffect, useRef, useState } from "react";
import { PipecatClient } from "@pipecat-ai/client-js";
import { ProtobufFrameSerializer, WebSocketTransport, WavMediaManager } from "@pipecat-ai/websocket-transport";
import { Headphones, LoaderCircle, Mic, MicOff, Phone, ShieldCheck, Sparkles, Volume2 } from "lucide-react";

type SessionState = "idle" | "requesting-mic" | "connecting" | "starting-assistant" | "connected" | "disconnecting" | "error";
type Message = { id: number; speaker: "You" | "Bajaj assistant"; text: string };

const stateLabels: Record<SessionState, string> = {
  idle: "Ready when you are",
  "requesting-mic": "Waiting for microphone permission…",
  connecting: "Connecting securely…",
  "starting-assistant": "Starting the voice assistant…",
  connected: "You’re connected",
  disconnecting: "Ending conversation…",
  error: "Connection needs attention",
};

function requestMicrophone(): Promise<MediaStream> {
  return new Promise((resolve, reject) => {
    let timedOut = false;
    const timer = window.setTimeout(() => {
      timedOut = true;
      reject(new Error("Microphone permission is still pending. Allow microphone access in your browser and try again."));
    }, 30000);

    navigator.mediaDevices.getUserMedia({ audio: true }).then(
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

function withTimeout<T>(promise: Promise<T>, milliseconds: number, message: string): Promise<T> {
  let timer = 0;
  return Promise.race([
    promise,
    new Promise<never>((_, reject) => {
      timer = window.setTimeout(() => reject(new Error(message)), milliseconds);
    }),
  ]).finally(() => window.clearTimeout(timer));
}

export default function App() {
  const clientRef = useRef<PipecatClient | null>(null);
  const audioRef = useRef<HTMLAudioElement>(null);
  const disconnectRequestedRef = useRef(false);
  const peerConnectedRef = useRef(false);
  const [sessionState, setSessionState] = useState<SessionState>("idle");
  const [muted, setMuted] = useState(false);
  const [errorText, setErrorText] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [audioBlocked, setAudioBlocked] = useState(false);

  useEffect(() => {
    return () => {
      void clientRef.current?.disconnect();
      clientRef.current = null;
    };
  }, []);

  const addMessage = (speaker: Message["speaker"], text: string) => {
    const cleanText = text.trim();
    if (!cleanText) return;
    setMessages((current) => [...current, { id: Date.now() + Math.random(), speaker, text: cleanText }]);
  };

  const connect = async () => {
    setSessionState("requesting-mic");
    setErrorText("");
    setMessages([]);
    setMuted(false);
    disconnectRequestedRef.current = false;
    peerConnectedRef.current = false;

    try {
      if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
        throw new Error("Microphone access requires localhost or a secure HTTPS connection.");
      }

      // Ask for microphone access explicitly so denial/device errors do not look
      // like an endless WebRTC connection attempt inside the client SDK.
      const microphoneStream = await requestMicrophone();
      microphoneStream.getTracks().forEach((track) => track.stop());

      setSessionState("connecting");
      const wsProtocol = window.location.protocol === "https:" ? "wss:" : "ws:";
      const transport = new WebSocketTransport({
        wsUrl: `${wsProtocol}//${window.location.host}/ws/voice`,
        serializer: new ProtobufFrameSerializer(),
        mediaManager: new WavMediaManager(),
      });
      const client = new PipecatClient({
        transport,
        enableMic: true,
        enableCam: false,
        callbacks: {
          onConnected: () => {
            peerConnectedRef.current = true;
            setSessionState("starting-assistant");
          },
          onBotReady: () => {
            setErrorText("");
            setSessionState("connected");
          },
          onTransportStateChanged: (state) => {
            if (state === "connected") setSessionState("starting-assistant");
          },
          onDisconnected: () => {
            if (!disconnectRequestedRef.current) {
              setSessionState("error");
              setErrorText("The voice connection closed unexpectedly. Check the backend terminal and try again.");
            }
            setMuted(false);
          },
          onUserTranscript: (data) => {
            if (data.final) addMessage("You", data.text);
          },
          onBotOutput: (data) => {
            if (data.will_be_spoken && data.spoken_status === "completed") {
              addMessage("Bajaj assistant", data.text);
            }
          },
          onTrackStarted: (track) => {
            if (track.kind !== "audio" || !audioRef.current) return;
            audioRef.current.srcObject = new MediaStream([track]);
            void audioRef.current.play().then(() => setAudioBlocked(false)).catch(() => setAudioBlocked(true));
          },
          onDeviceError: () => {
            setErrorText("Microphone access failed. Check browser permissions and try again.");
            setSessionState("error");
          },
          onError: (message) => {
            const details = message.data as { error?: string } | undefined;
            setErrorText(details?.error || "The voice session encountered an error.");
            setSessionState("error");
          },
        },
      });
      clientRef.current = client;
      setSessionState("starting-assistant");
      await withTimeout(
        client.connect(),
        45000,
        peerConnectedRef.current
          ? "The voice connection opened, but the assistant did not become ready. Check the backend terminal for a pipeline or API error."
          : "The voice WebSocket did not connect. Confirm the backend is running and open the page from this app's local address.",
      );
      setSessionState("connected");
    } catch (error) {
      const client = clientRef.current;
      clientRef.current = null;
      if (client) await client.disconnect().catch(() => undefined);
      setSessionState("error");
      setErrorText(error instanceof Error ? error.message : "Unable to start the voice session.");
    }
  };

  const disconnect = async () => {
    disconnectRequestedRef.current = true;
    setSessionState("disconnecting");
    const client = clientRef.current;
    clientRef.current = null;
    try {
      await client?.disconnect();
    } finally {
      setSessionState("idle");
      setMuted(false);
      if (audioRef.current) audioRef.current.srcObject = null;
    }
  };

  const toggleMute = () => {
    const nextMuted = !muted;
    clientRef.current?.enableMic(!nextMuted);
    setMuted(nextMuted);
  };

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
          <p className="call-hint">{active ? "Speak naturally in Hindi, English, or Hinglish." : sessionState === "requesting-mic" ? "Allow microphone access in the browser permission prompt." : sessionState === "starting-assistant" ? "Microphone is ready. Waiting for the assistant service to finish starting." : "Tap below to begin. Your browser will ask for microphone access."}</p>

          {errorText && <p className="error-message" role="alert">{errorText}</p>}
          {audioBlocked && <button className="audio-retry" onClick={() => void audioRef.current?.play()}>Tap to enable assistant audio</button>}

          <div className="call-actions">
            {active ? (
              <>
                <button className={`control-button ${muted ? "muted" : ""}`} onClick={toggleMute} aria-label={muted ? "Unmute microphone" : "Mute microphone"}>
                  {muted ? <MicOff size={20} /> : <Mic size={20} />}
                </button>
                <button className="hangup-button" onClick={() => void disconnect()}><Phone size={19} /> End conversation</button>
              </>
            ) : (
              <button className="start-button" disabled={busy} onClick={() => void connect()}>
                {busy ? <LoaderCircle className="spinner" size={19} /> : <Phone size={19} />}
                {busy ? "Connecting" : "Start conversation"}
              </button>
            )}
          </div>
          <p className="privacy-copy">Your voice is processed by our AI service providers to respond in real time.</p>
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
      <audio ref={audioRef} autoPlay playsInline />
    </main>
  );
}