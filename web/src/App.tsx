import React, { useEffect, useState } from 'react';
import { api } from './api';
import { ChatView } from './components/ChatView';
import { DataView } from './components/DataView';
import { TrainingView } from './components/TrainingView';
import { ModelsView } from './components/ModelsView';
import { RagSettingsView } from './components/RagSettingsView';

type Tab = 'chat' | 'data' | 'training' | 'models' | 'rag';

export const App: React.FC = () => {
  const [tab, setTab] = useState<Tab>('chat');
  const [hardware, setHardware] = useState<any>(null);
  const [runtime, setRuntime] = useState<any>(null);
  const [toast, setToast] = useState<string | null>(null);

  const notify = (msg: string) => {
    setToast(msg);
    setTimeout(() => setToast((cur) => (cur === msg ? null : cur)), 4500);
  };

  const refreshStatus = async () => {
    try {
      const [hw, hl] = await Promise.all([api<any>('/api/hardware'), api<any>('/api/health')]);
      setHardware(hw);
      setRuntime(hl.runtime);
    } catch {
      // ignore initial poll
    }
  };

  useEffect(() => {
    refreshStatus();
    const id = setInterval(refreshStatus, 10000);
    return () => clearInterval(id);
  }, []);

  const hw = hardware?.hardware;

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <h1>AI_LM_TLV</h1>
          <span>100 % Lokale From-Scratch-KI</span>
        </div>

        <button className={`nav-btn ${tab === 'chat' ? 'active' : ''}`} onClick={() => setTab('chat')}>💬 Chat &amp; Agent</button>
        <button className={`nav-btn ${tab === 'data' ? 'active' : ''}`} onClick={() => setTab('data')}>📚 Daten &amp; Tokenizer</button>
        <button className={`nav-btn ${tab === 'training' ? 'active' : ''}`} onClick={() => setTab('training')}>🔥 Training Studio</button>
        <button className={`nav-btn ${tab === 'models' ? 'active' : ''}`} onClick={() => setTab('models')}>🧠 Modelle &amp; Eval</button>
        <button className={`nav-btn ${tab === 'rag' ? 'active' : ''}`} onClick={() => setTab('rag')}>🛡️ RAG &amp; Kontrolle</button>

        <div className="sidebar-footer">
          <div className={`pill ${hw?.cuda_available ? 'ok' : 'warn'}`}>
            {hw?.cuda_available ? `GPU: ${hw.gpu_name?.replace('NVIDIA GeForce ', '')}` : 'CPU-Modus'}
          </div>
          {hw?.cuda_available && (
            <div style={{ fontSize: 11 }}>VRAM frei: {hardware?.vram_live?.free_gb ?? hw.vram_free_gb} / {hw.vram_total_gb} GB</div>
          )}
          <div className={`pill ${runtime?.loaded ? 'info' : ''}`}>
            {runtime?.loaded ? `Modell: ${runtime.checkpoint_id}` : 'Kein Modell geladen'}
          </div>
          <div style={{ fontSize: 10.5, opacity: 0.7 }}>100 % Offline · 127.0.0.1</div>
        </div>
      </aside>

      <main className="main-area">
        {tab === 'chat' && <ChatView notify={notify} activeCheckpoint={runtime?.checkpoint_id || null} />}
        {tab === 'data' && <DataView notify={notify} />}
        {tab === 'training' && <TrainingView notify={notify} hardware={hardware} />}
        {tab === 'models' && <ModelsView notify={notify} onModelChanged={refreshStatus} />}
        {tab === 'rag' && <RagSettingsView notify={notify} hardware={hardware} />}
      </main>

      {toast && <div className="toast">{toast}</div>}
    </div>
  );
};
