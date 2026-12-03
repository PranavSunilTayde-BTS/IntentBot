import { useEffect, useRef, useState } from "react";
import type { PipecatClient } from "@pipecat-ai/client-js";
import { SmallWebRTCTransport } from "@pipecat-ai/small-webrtc-transport";
import { Headphones, LoaderCircle, Mic, MicOff, Phone, ShieldCheck, Sparkles, Volume2 } from "lucide-react";

type SessionState = "idle" | "connecting" | "connected" | "disconnecting" | "error";
type Message = { id: number; speaker: "You" | "Bajaj assistant"; text: string };

const stateLabels: Record<SessionState, string> = {
  idle: "Ready when you are",
  connecting: "Connecting securely…",
  connected: "You’re connected",
  disconnecting: "Ending conversation…",
  error: "Connection needs attention",
};

export default function App() {
  const clientRef = useRef<PipecatClient | null>(null);
  const audioRef = useRef<HTMLAudioElement>(null);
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
    setSessionState("connecting");
    setErrorText("");
    setMessages([]);
    setMuted(false);

    try {
      const configResponse = await fetch("/api/ice-config");
      if (!configResponse.ok) throw new Error("Could not load WebRTC connection settings.");
      const { iceServers } = (await configResponse.json()) as { iceServers: RTCIceServer[] };
      const transport = new SmallWebRTCTransport({ iceServers });
      const client = new (await import("@pipecat-ai/client-js")).PipecatClient({
        transport,
        enableMic: true,
        enableCam: false,
        callbacks: {
          onConnected: () => setSessionState("connected"),
          onDisconnected: () => {
            setSessionState("idle");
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
      await client.connect({ webrtcRequestParams: { endpoint: "/api/offer" } });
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
  const busy = sessionState === "connecting" || sessionState === "disconnecting";

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="Bajaj Markets home">
          <span className="brand-mark">B</span>
          <span className="brand-name">BAJAJ <strong>MARKETS</strong></span>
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
          <p className="call-hint">{active ? "Speak naturally in Hindi, English, or Hinglish." : "Tap below to begin. Your browser will ask for microphone access."}</p>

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