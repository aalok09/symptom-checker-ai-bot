import { useState } from "react";
import axios from "axios";

type Msg = { text: string; who: "user" | "bot" };

export default function App() {
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [input, setInput] = useState("");

  const send = async () => {
    const q = input.trim();
    if (!q) return;
    setMsgs((m) => [...m, { text: q, who: "user" }]);
    setInput("");
    try {
      const { data } = await axios.post("http://localhost:5000/chat", { message: q });
      setMsgs((m) => [...m, { text: data.reply, who: "bot" }]);
    } catch (e) {
      setMsgs((m) => [...m, { text: "Backend not reachable on http://localhost:5000", who: "bot" }]);
    }
  };

  return (
    <div style={{ maxWidth: 720, margin: "40px auto", fontFamily: "Inter, system-ui" }}>
      <h1>Symptom Checker AI Bot</h1>
      <p style={{ color: "#666", marginTop: -8 }}>
        Scope: <b>Abdominal pain in adults</b> • Answers only from trained data
      </p>
      <div style={{ border: "1px solid #ddd", borderRadius: 12, padding: 16, height: 420, overflowY: "auto", background: "#fff" }}>
        {msgs.map((m, i) => (
          <div key={i} style={{ textAlign: m.who === "user" ? "right" : "left", margin: "6px 0" }}>
            <span
              style={{
                display: "inline-block",
                padding: "10px 12px",
                borderRadius: 10,
                background: m.who === "user" ? "#e8f0fe" : "#f7f7f7",
              }}
            >
              {m.text}
            </span>
          </div>
        ))}
      </div>
      <div style={{ display: "flex", gap: 8, marginTop: 12 }}>
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && send()}
          placeholder="Ask about abdominal pain in adults…"
          style={{ flex: 1, padding: 12, borderRadius: 10, border: "1px solid #ddd" }}
        />
        <button onClick={send} style={{ padding: "12px 16px", borderRadius: 10, border: "1px solid #333", background:"#fff" }}>
          Send
        </button>
      </div>
    </div>
  );
}
