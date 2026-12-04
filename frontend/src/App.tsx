import { useEffect, useRef, useState } from "react";
import { Headphones, LoaderCircle, Mic, MicOff, Phone, ShieldCheck, Sparkles, Volume2 } from "lucide-react";

type SessionState = "idle" | "requesting-mic" | "connecting" | "starting-assistant" | "connected" | "disconnecting" | "error";
type Speaker = "You" | "Bajaj assistant";
type ChatRole = "user" | "assistant";
type Message = { id: number; speaker: Speaker; text: string };
type ChatTurn = { role: ChatRole; content: string };
type RecognitionResultEvent = {
  resultIndex: number;
  results: ArrayLike<{ isFinal: boolean; 0: { transcript: string } }>;
};
type RecognitionErrorEvent = { error: string };
type BrowserRecognition = {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  onresult: ((event: RecognitionResultEvent) => void) | null;
  onerror: ((event: RecognitionErrorEvent) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
  abort: () => void;
};
type BrowserRecognitionConstructor = new () => BrowserRecognition;

declare global {
  interface Window {
    SpeechRecognition?: BrowserRecognitionConstructor;
    webkitSpeechRecognition?: BrowserRecognitionConstructor;
  }
}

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

async function requestAssistantReply(messages: ChatTurn[]): Promise<string> {
  const response = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ messages }),
  });
  const result = (await response.json()) as { reply?: string; detail?: string };
  if (!response.ok) throw new Error(result.detail || "The Azure OpenAI request failed.");
  if (!result.reply) throw new Error("Azure OpenAI returned an empty reply.");
  return result.reply;
}

async function requestAzureSpeech(text: string): Promise<Blob> {
  const response = await fetch("/api/speech", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  if (!response.ok) {
    const result = (await response.json()) as { detail?: string };
    throw new Error(result.detail || "Azure Speech could not synthesize speech.");
  }
  return response.blob();
}

export default function App() {
  const recognitionRef = useRef<BrowserRecognition | null>(null);
  const audioRef = useRef<HTMLAudioElement>(null);
  const audioUrlRef = useRef<string | null>(null);
  const conversationRef = useRef<ChatTurn[]>([]);
  const activeRef = useRef(false);
  const mutedRef = useRef(false);
  const busyRef = useRef(false);
  const [sessionState, setSessionState] = useState<SessionState>("idle");
  const [muted, setMuted] = useState(false);
  const [errorText, setErrorText] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);

  const addMessage = (speaker: Speaker, text: string) => {
    const cleanText = text.trim();
    if (!cleanText) return;
    setMessages((current) => [...current, { id: Date.now() + Math.random(), speaker, text: cleanText }]);
  };

  const startListening = () => {
    if (!activeRef.current || mutedRef.current || busyRef.current || !recognitionRef.current) return;
    try {
      recognitionRef.current.start();
    } catch {
      // A recognition instance may still be transitioning from its prior turn.
    }
  };

  const speakAndResume = async (text: string) => {
    const audio = audioRef.current;
    if (!audio) {
      busyRef.current = false;
      setErrorText("Audio playback is unavailable in this browser.");
      return;
    }
    try {
      const blob = await requestAzureSpeech(text);
      if (!activeRef.current) {
        busyRef.current = false;
        return;
      }
      if (audioUrlRef.current) URL.revokeObjectURL(audioUrlRef.current);
      audioUrlRef.current = URL.createObjectURL(blob);
      audio.src = audioUrlRef.current;
      audio.onended = () => {
        busyRef.current = false;
        if (activeRef.current && !mutedRef.current) window.setTimeout(startListening, 250);
      };
      audio.onerror = () => {
        busyRef.current = false;
        setErrorText("Azure Speech audio could not be played by the browser.");
        if (activeRef.current && !mutedRef.current) window.setTimeout(startListening, 250);
      };
      await audio.play();
    } catch (error) {
      busyRef.current = false;
      setErrorText(error instanceof Error ? error.message : "Azure Speech could not synthesize speech.");
      if (activeRef.current && !mutedRef.current) window.setTimeout(startListening, 300);
    }
  };

  const handleUserText = async (text: string) => {
    const cleanText = text.trim();
    if (!cleanText || busyRef.current || !activeRef.current) return;
    busyRef.current = true;
    recognitionRef.current?.stop();
    setErrorText("");
    addMessage("You", cleanText);
    conversationRef.current = [...conversationRef.current, { role: "user", content: cleanText }];

    try {
      const reply = await requestAssistantReply(conversationRef.current);
      conversationRef.current = [...conversationRef.current, { role: "assistant", content: reply }];
      addMessage("Bajaj assistant", reply);
      speakAndResume(reply);
    } catch (error) {
      busyRef.current = false;
      setErrorText(error instanceof Error ? error.message : "Unable to get the assistant response.");
      if (activeRef.current && !mutedRef.current) window.setTimeout(startListening, 300);
    }
  };

  const connect = async () => {
    setSessionState("requesting-mic");
    setErrorText("");
    setMessages([]);
    conversationRef.current = [];
    setMuted(false);
    mutedRef.current = false;
    busyRef.current = true;

    try {
      const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (!Recognition) {
        throw new Error("Voice recognition is not supported by this browser. Use current Chrome or Edge.");
      }
      if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
        throw new Error("Microphone access requires localhost or a secure HTTPS connection.");
      }

      const microphoneStream = await requestMicrophone();
      microphoneStream.getTracks().forEach((track) => track.stop());

      const recognition = new Recognition();
      recognition.lang = "hi-IN";
      recognition.continuous = true;
      recognition.interimResults = false;
      recognition.onresult = (event) => {
        for (let index = event.resultIndex; index < event.results.length; index += 1) {
          const result = event.results[index][0];
          if (event.results[index].isFinal) {
            void handleUserText(result.transcript);
          }
        }
      };
      recognition.onerror = (event) => {
        if (event.error === "not-allowed" || event.error === "service-not-allowed") {
          activeRef.current = false;
          busyRef.current = false;
          setSessionState("error");
          setErrorText("Browser speech recognition permission was denied. Allow microphone and speech recognition access, then retry.");
        } else if (event.error !== "aborted" && event.error !== "no-speech") {
          setErrorText(`Browser speech recognition error: ${event.error}.`);
        }
      };
      recognition.onend = () => {
        if (activeRef.current && !mutedRef.current && !busyRef.current) {
          window.setTimeout(startListening, 250);
        }
      };
      recognitionRef.current = recognition;
      activeRef.current = true;
      setSessionState("starting-assistant");

      const greeting = await requestAssistantReply([]);
      conversationRef.current = [{ role: "assistant", content: greeting }];
      addMessage("Bajaj assistant", greeting);
      setSessionState("connected");
      speakAndResume(greeting);
    } catch (error) {
      activeRef.current = false;
      busyRef.current = false;
      recognitionRef.current?.abort();
      recognitionRef.current = null;
      setSessionState("error");
      setErrorText(error instanceof Error ? error.message : "Unable to start the voice session.");
    }
  };

  const disconnect = () => {
    activeRef.current = false;
    mutedRef.current = false;
    busyRef.current = false;
    recognitionRef.current?.abort();
    recognitionRef.current = null;
      if (audioRef.current) {
        audioRef.current.pause();
        audioRef.current.removeAttribute("src");
      }
      if (audioUrlRef.current) URL.revokeObjectURL(audioUrlRef.current);
      audioUrlRef.current = null;
    setMuted(false);
    setSessionState("idle");
  };

  const toggleMute = () => {
    const nextMuted = !muted;
    setMuted(nextMuted);
    mutedRef.current = nextMuted;
    if (nextMuted) recognitionRef.current?.stop();
    else startListening();
  };

  useEffect(() => () => {
    activeRef.current = false;
    recognitionRef.current?.abort();
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.removeAttribute("src");
    }
    if (audioUrlRef.current) URL.revokeObjectURL(audioUrlRef.current);
    audioUrlRef.current = null;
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
          <p className="call-hint">{active ? "Speak naturally in Hindi, English, or Hinglish." : sessionState === "requesting-mic" ? "Allow microphone access in the browser permission prompt." : sessionState === "starting-assistant" ? "Connecting to Azure OpenAI and preparing the greeting." : "Tap below to begin. Your browser will ask for microphone access."}</p>

          {errorText && <p className="error-message" role="alert">{errorText}</p>}

          <div className="call-actions">
            {active ? (
              <>
                <button className={`control-button ${muted ? "muted" : ""}`} onClick={toggleMute} aria-label={muted ? "Unmute microphone" : "Mute microphone"}>
                  {muted ? <MicOff size={20} /> : <Mic size={20} />}
                </button>
                <button className="hangup-button" onClick={disconnect}><Phone size={19} /> End conversation</button>
              </>
            ) : (
              <button className="start-button" disabled={busy} onClick={() => void connect()}>
                {busy ? <LoaderCircle className="spinner" size={19} /> : <Phone size={19} />}
                {busy ? "Connecting" : "Start conversation"}
              </button>
            )}
          </div>
          <p className="privacy-copy">Browser speech recognition sends text to Azure OpenAI. Assistant speech is generated by Azure Speech; service keys remain on the server.</p>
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
      <audio ref={audioRef} playsInline />
    </main>
  );
}
