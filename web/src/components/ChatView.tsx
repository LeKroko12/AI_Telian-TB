import React, { useEffect, useRef, useState } from 'react';
import { api, wsUrl } from '../api';
import { MarkdownMessage } from './MarkdownMessage';

interface ChatMessage {
  id?: string;
  role: string;
  content: string;
  thought?: string | null;
  tool_events?: any[];
  rag_sources?: any[];
  feedback?: number;
}

interface PendingApproval {
  call_id: string;
  name: string;
  category: string;
  arguments: Record<string, any>;
  preview: string;
  diff?: string | null;
}

export const ChatView: React.FC<{ notify: (msg: string) => void; activeCheckpoint: string | null }> = ({
  notify,
  activeCheckpoint,
}) => {
  const [conversations, setConversations] = useState<any[]>([]);
  const [activeConvId, setActiveConvId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState('');
  const [mode, setMode] = useState<'chat' | 'agent'>('agent');
  const [useRag, setUseRag] = useState(true);
  const [temperature, setTemperature] = useState(0.7);
  const [maxTokens, setMaxTokens] = useState(256);
  const [streaming, setStreaming] = useState(false);
  const [streamText, setStreamText] = useState('');
  const [streamThought, setStreamThought] = useState('');
  const [streamTools, setStreamTools] = useState<any[]>([]);
  const [streamRag, setStreamRag] = useState<any[]>([]);
  const [approval, setApproval] = useState<PendingApproval | null>(null);
  const [dpoTarget, setDpoTarget] = useState<{ msgId: string; prompt: string; rejected: string } | null>(null);
  const [dpoChosen, setDpoChosen] = useState('');
  const [wsConnected, setWsConnected] = useState(false);

  const wsRef = useRef<WebSocket | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);

  const loadConversations = async () => {
    const list = await api<any[]>('/api/conversations');
    setConversations(list);
  };

  const openConversation = async (cid: string) => {
    setActiveConvId(cid);
    const data = await api<any>(`/api/conversations/${cid}`);
    setMessages(data.messages || []);
  };

  useEffect(() => {
    loadConversations();
    let closedByUnmount = false;
    let reconnectTimer: number | null = null;

    const connect = () => {
      const ws = new WebSocket(wsUrl('/ws/chat'));
      wsRef.current = ws;

      ws.onopen = () => setWsConnected(true);

      ws.onmessage = (ev) => {
        const msg = JSON.parse(ev.data);
        if (msg.type === 'conversation_created') {
          setActiveConvId(msg.conversation.id);
          loadConversations();
        } else if (msg.type === 'token') {
          setStreamText((prev) => prev + (msg.text || ''));
        } else if (msg.type === 'thought') {
          setStreamThought((prev) => (prev ? prev + '\n' : '') + msg.text);
        } else if (msg.type === 'rag_context') {
          setStreamRag(msg.sources || []);
        } else if (msg.type === 'tool_result') {
          setStreamTools((prev) => [...prev, msg.data]);
        } else if (msg.type === 'approval_required') {
          setApproval(msg.data);
        } else if (msg.type === 'done') {
          setStreaming(false);
          setApproval(null);
          setMessages((prev) => [...prev, msg.message]);
          setStreamText('');
          setStreamThought('');
          setStreamTools([]);
          setStreamRag([]);
          loadConversations();
        } else if (msg.type === 'error') {
          setStreaming(false);
          setApproval(null);
          notify(`Fehler: ${msg.error}`);
        }
      };

      ws.onclose = () => {
        setWsConnected(false);
        setStreaming(false);
        setApproval(null);
        if (!closedByUnmount) {
          reconnectTimer = window.setTimeout(connect, 1500);
        }
      };
    };

    connect();
    return () => {
      closedByUnmount = true;
      if (reconnectTimer !== null) window.clearTimeout(reconnectTimer);
      wsRef.current?.close();
    };
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, streamText, approval]);

  const sendMessage = () => {
    const trimmed = input.trim();
    if (!trimmed || streaming) return;
    if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
      notify('WebSocket nicht verbunden — Seite kurz neu laden.');
      return;
    }
    setMessages((prev) => [...prev, { role: 'user', content: trimmed }]);
    setInput('');
    setStreaming(true);
    setStreamText('');
    setStreamThought('');
    setStreamTools([]);
    setStreamRag([]);

    wsRef.current.send(
      JSON.stringify({
        type: 'send',
        conversation_id: activeConvId,
        message: trimmed,
        mode,
        use_rag: useRag,
        checkpoint_id: activeCheckpoint,
        sampling: { temperature, max_new_tokens: maxTokens, top_p: 0.9, top_k: 50, min_p: 0.05, repetition_penalty: 1.1 },
      })
    );
  };

  const respondApproval = (approved: boolean) => {
    if (!approval || !wsRef.current) return;
    wsRef.current.send(JSON.stringify({ type: 'approval_response', call_id: approval.call_id, approved }));
    setApproval(null);
  };

  const cancelGeneration = () => {
    wsRef.current?.send(JSON.stringify({ type: 'cancel' }));
  };

  const newChat = async () => {
    const conv = await api<any>('/api/conversations', {
      method: 'POST',
      body: JSON.stringify({ title: 'Neuer Chat', mode }),
    });
    setActiveConvId(conv.id);
    setMessages([]);
    loadConversations();
  };

  const submitFeedback = async (msg: ChatMessage, idx: number, score: number) => {
    if (!msg.id) return;
    if (score < 0) {
      const prevUser = [...messages.slice(0, idx)].reverse().find((m) => m.role === 'user');
      setDpoTarget({ msgId: msg.id, prompt: prevUser?.content || '', rejected: msg.content });
      setDpoChosen('');
      return;
    }
    await api(`/api/messages/${msg.id}/feedback`, { method: 'POST', body: JSON.stringify({ feedback: 1 }) });
    setMessages((prev) => prev.map((m) => (m.id === msg.id ? { ...m, feedback: 1 } : m)));
    notify('Positives Feedback gespeichert!');
  };

  const saveDpoCorrection = async () => {
    if (!dpoTarget || !dpoChosen.trim()) return;
    await api(`/api/messages/${dpoTarget.msgId}/feedback`, {
      method: 'POST',
      body: JSON.stringify({
        feedback: -1,
        prompt: dpoTarget.prompt,
        chosen: dpoChosen.trim(),
        rejected: dpoTarget.rejected,
      }),
    });
    setMessages((prev) => prev.map((m) => (m.id === dpoTarget.msgId ? { ...m, feedback: -1 } : m)));
    setDpoTarget(null);
    notify('Korrektur als DPO-Trainingspaar gespeichert!');
  };

  return (
    <div className="col" style={{ height: '100%' }}>
      <div className="page-header">
        <div>
          <h2>Chat &amp; Agent Studio</h2>
          <div className="subtitle">100 % lokale Inferenz · Slash-Befehle: <code>/rag</code>, <code>/ls</code>, <code>/read</code>, <code>/grep</code></div>
        </div>
        <button className="btn primary" onClick={newChat}>+ Neuer Chat</button>
      </div>

      <div className="chat-layout">
        <div className="conv-list">
          <strong style={{ fontSize: 12, color: 'var(--text-2)', padding: '2px 6px' }}>Verlauf</strong>
          {conversations.map((c) => (
            <div key={c.id} className={`conv-item ${c.id === activeConvId ? 'active' : ''}`} onClick={() => openConversation(c.id)}>
              <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{c.title}</span>
              <button
                className="btn sm danger"
                onClick={async (e) => {
                  e.stopPropagation();
                  await api(`/api/conversations/${c.id}`, { method: 'DELETE' });
                  if (activeConvId === c.id) { setActiveConvId(null); setMessages([]); }
                  loadConversations();
                }}
              >
                ×
              </button>
            </div>
          ))}
        </div>

        <div className="chat-main">
          <div className="chat-toolbar">
            <div className="row">
              <button className={`btn sm ${mode === 'chat' ? 'primary' : ''}`} onClick={() => setMode('chat')}>Chat-Modus</button>
              <button className={`btn sm ${mode === 'agent' ? 'primary' : ''}`} onClick={() => setMode('agent')}>Agent-Modus (Tools)</button>
              <label style={{ flexDirection: 'row', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
                <input type="checkbox" checked={useRag} onChange={(e) => setUseRag(e.target.checked)} />
                Lokales RAG
              </label>
              <span className={`pill ${wsConnected ? 'ok' : 'warn'}`}>{wsConnected ? '● Verbunden' : '○ Verbindet...'}</span>
            </div>
            <div className="row">
              <label style={{ flexDirection: 'row', alignItems: 'center', gap: 6 }}>
                Temp:
                <input type="number" step="0.1" min="0" max="2" value={temperature} onChange={(e) => setTemperature(Number(e.target.value))} style={{ width: 64 }} />
              </label>
              <label style={{ flexDirection: 'row', alignItems: 'center', gap: 6 }}>
                Max Tokens:
                <input type="number" step="32" min="16" max="2048" value={maxTokens} onChange={(e) => setMaxTokens(Number(e.target.value))} style={{ width: 76 }} />
              </label>
            </div>
          </div>

          <div className="chat-messages">
            {messages.length === 0 && !streaming && (
              <div style={{ margin: 'auto', textAlign: 'center', color: 'var(--text-2)', maxWidth: 520 }}>
                <h3 style={{ color: 'var(--accent)' }}>Bereit für deine lokale KI</h3>
                <p>Stelle Fragen, programmiere im Agent-Modus oder nutze direkte Werkzeuge wie <code>/ls</code>, <code>/rag</code> oder <code>/read</code>.</p>
                <div className="row" style={{ justifyContent: 'center', marginTop: 10 }}>
                  {['Hallo! Wer bist du?', 'Was ist RMSNorm?', '/ls .', '/rag Chunked Cross Entropy'].map((q) => (
                    <button key={q} className="chip-btn" onClick={() => setInput(q)}>{q}</button>
                  ))}
                </div>
              </div>
            )}

            {messages.map((m, i) => (
              <div key={m.id || i} className={`msg ${m.role === 'user' ? 'user' : 'assistant'}`}>
                <div className="msg-meta">
                  <strong>{m.role === 'user' ? 'Du' : 'AI_LM_TLV'}</strong>
                  {m.role === 'assistant' && m.id && (
                    <div className="row" style={{ gap: 4 }}>
                      <button className="btn sm" onClick={() => submitFeedback(m, i, 1)} title="Gute Antwort">👍</button>
                      <button className="btn sm" onClick={() => submitFeedback(m, i, -1)} title="Verbessern (DPO-Paar)">👎 Korrigieren</button>
                    </div>
                  )}
                </div>
                {m.rag_sources && m.rag_sources.length > 0 && (
                  <div className="row" style={{ marginBottom: 6 }}>
                    {m.rag_sources.slice(0, 4).map((s: any, idx: number) => (
                      <span key={idx} className="pill info">RAG: {s.title}</span>
                    ))}
                  </div>
                )}
                {m.thought && (
                  <details className="thought-box">
                    <summary style={{ cursor: 'pointer', fontWeight: 600 }}>Gedankengang (&lt;|think|&gt;)</summary>
                    <div style={{ marginTop: 6 }}>{m.thought}</div>
                  </details>
                )}
                {m.tool_events && m.tool_events.length > 0 && m.tool_events.map((ev: any, idx: number) => (
                  <details key={idx} className="tool-card">
                    <summary style={{ cursor: 'pointer' }}>
                      Tool: <code>{ev.name}</code> — <span className={`pill ${ev.ok ? 'ok' : 'danger'}`}>{ev.ok ? 'OK' : 'Abgelehnt/Fehler'}</span>
                    </summary>
                    <pre className="code-box" style={{ marginTop: 6 }}>{JSON.stringify(ev, null, 2)}</pre>
                  </details>
                ))}
                <MarkdownMessage content={m.content || '(Keine Textausgabe)'} />
              </div>
            ))}

            {streaming && (
              <div className="msg assistant">
                <div className="msg-meta"><strong>AI_LM_TLV (generiert...)</strong></div>
                {streamRag.length > 0 && (
                  <div className="row" style={{ marginBottom: 6 }}>
                    {streamRag.slice(0, 4).map((s: any, idx: number) => <span key={idx} className="pill info">RAG: {s.title}</span>)}
                  </div>
                )}
                {streamThought && <div className="thought-box">{streamThought}</div>}
                {streamTools.map((ev, idx) => (
                  <div key={idx} className="tool-card">Tool <code>{ev.name}</code>: {ev.ok ? 'OK' : ev.error}</div>
                ))}
                <MarkdownMessage content={streamText || '...'} />
              </div>
            )}
            <div ref={endRef} />
          </div>

          {approval && (
            <div className="approval-banner">
              <div className="row" style={{ justifyContent: 'space-between' }}>
                <strong>⚠️ Freigabe erforderlich: <code>{approval.name}</code> ({approval.category})</strong>
                <div className="row">
                  <button className="btn success sm" onClick={() => respondApproval(true)}>Erlauben</button>
                  <button className="btn danger sm" onClick={() => respondApproval(false)}>Ablehnen</button>
                </div>
              </div>
              <div style={{ fontSize: 12.5 }}>{approval.preview}</div>
              {approval.diff && <pre className="code-box">{approval.diff}</pre>}
            </div>
          )}

          {dpoTarget && (
            <div className="approval-banner" style={{ borderColor: 'var(--purple)' }}>
              <strong>DPO-Training: Wie hätte die ideale Antwort lauten sollen?</strong>
              <textarea rows={3} value={dpoChosen} onChange={(e) => setDpoChosen(e.target.value)} placeholder="Schreibe die gewünschte bessere Antwort..." />
              <div className="row">
                <button className="btn primary sm" onClick={saveDpoCorrection}>Als DPO-Paar speichern</button>
                <button className="btn sm" onClick={() => setDpoTarget(null)}>Abbrechen</button>
              </div>
            </div>
          )}

          <div className="chat-composer">
            <textarea
              className="grow"
              rows={2}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  sendMessage();
                }
              }}
              placeholder="Nachricht an AI_LM_TLV... (Enter zum Senden, Shift+Enter für neue Zeile)"
            />
            {streaming ? (
              <button className="btn danger" onClick={cancelGeneration}>Stopp</button>
            ) : (
              <button className="btn primary" onClick={sendMessage}>Senden</button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
