import React, { useEffect, useState } from 'react';
import { api, Checkpoint } from '../api';

export const ModelsView: React.FC<{ notify: (msg: string) => void; onModelChanged: () => void }> = ({
  notify,
  onModelChanged,
}) => {
  const [checkpoints, setCheckpoints] = useState<Checkpoint[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [ckptA, setCkptA] = useState('');
  const [ckptB, setCkptB] = useState('');
  const [prompts, setPrompts] = useState('Wer bist du?\nSchreibe eine Python-Funktion.');
  const [compareRes, setCompareRes] = useState<any>(null);
  const [busy, setBusy] = useState(false);

  const load = async () => {
    const res = await api<any>('/api/models');
    setCheckpoints(res.checkpoints || []);
    setActiveId(res.runtime?.checkpoint_id || res.active_checkpoint_id || null);
    if (res.checkpoints?.length >= 2 && !ckptA) {
      setCkptA(res.checkpoints[0].id);
      setCkptB(res.checkpoints[1].id);
    } else if (res.checkpoints?.length === 1 && !ckptA) {
      setCkptA(res.checkpoints[0].id);
      setCkptB(res.checkpoints[0].id);
    }
  };

  useEffect(() => { load(); }, []);

  const activate = async (id: string) => {
    setBusy(true);
    try {
      await api(`/api/models/${id}/load`, { method: 'POST' });
      notify(`Checkpoint ${id} auf GPU/CPU geladen!`);
      await load();
      onModelChanged();
    } catch (e: any) { notify(e.message); }
    finally { setBusy(false); }
  };

  const exportInt8 = async (id: string) => {
    setBusy(true);
    try {
      const res = await api<any>(`/api/models/${id}/export-int8`, { method: 'POST' });
      notify(`INT8-Modell exportiert: ${res.checkpoint.id}`);
      await load();
    } catch (e: any) { notify(e.message); }
    finally { setBusy(false); }
  };

  const runCompare = async () => {
    if (!ckptA || !ckptB) return;
    setBusy(true);
    try {
      const list = prompts.split('\n').map((s) => s.trim()).filter(Boolean);
      const res = await api<any>('/api/models/compare', {
        method: 'POST',
        body: JSON.stringify({ checkpoint_a: ckptA, checkpoint_b: ckptB, prompts: list }),
      });
      setCompareRes(res);
    } catch (e: any) { notify(e.message); }
    finally { setBusy(false); }
  };

  return (
    <div className="col" style={{ gap: 16 }}>
      <div className="page-header">
        <div>
          <h2>Modelle, Checkpoints &amp; A/B-Evaluation</h2>
          <div className="subtitle">Alle Checkpoints liegen 100 % lokal als Safetensors auf deiner Festplatte</div>
        </div>
        <button className="btn" onClick={async () => { await api('/api/models/unload', { method: 'POST' }); load(); onModelChanged(); notify('Modell aus VRAM entladen.'); }}>
          VRAM leeren
        </button>
      </div>

      <div className="card">
        <h3>Lokale Checkpoints ({checkpoints.length})</h3>
        <table>
          <thead>
            <tr><th>Name</th><th>ID</th><th>Stage</th><th>Preset</th><th>Parameter</th><th>Step</th><th>Loss</th><th>Aktionen</th></tr>
          </thead>
          <tbody>
            {checkpoints.map((c) => (
              <tr key={c.id}>
                <td>
                  <strong>{c.name}</strong> {c.id === activeId && <span className="pill ok">Aktiv</span>}
                </td>
                <td><code>{c.id}</code></td>
                <td><span className="pill info">{c.stage}</span></td>
                <td>{c.preset}</td>
                <td>{(c.param_count / 1e6).toFixed(2)}M</td>
                <td>{c.step}</td>
                <td>{c.train_loss !== null ? c.train_loss.toFixed(4) : '-'}</td>
                <td className="row">
                  <button className="btn sm primary" disabled={busy} onClick={() => activate(c.id)}>Laden</button>
                  {c.stage !== 'quantized' && (
                    <button className="btn sm success" disabled={busy} onClick={() => exportInt8(c.id)}>INT8 Export</button>
                  )}
                  <button className="btn sm danger" onClick={async () => { await api(`/api/models/${c.id}`, { method: 'DELETE' }); load(); }}>×</button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="card">
        <h3>A/B Checkpoint-Vergleich</h3>
        <div className="grid-2">
          <label>
            Modell A
            <select value={ckptA} onChange={(e) => setCkptA(e.target.value)}>
              {checkpoints.map((c) => <option key={c.id} value={c.id}>{c.name} ({c.id})</option>)}
            </select>
          </label>
          <label>
            Modell B
            <select value={ckptB} onChange={(e) => setCkptB(e.target.value)}>
              {checkpoints.map((c) => <option key={c.id} value={c.id}>{c.name} ({c.id})</option>)}
            </select>
          </label>
        </div>
        <label>
          Test-Prompts (eine Zeile pro Prompt)
          <textarea rows={3} value={prompts} onChange={(e) => setPrompts(e.target.value)} />
        </label>
        <div><button className="btn primary" disabled={busy || !ckptA || !ckptB} onClick={runCompare}>Vergleich starten</button></div>

        {compareRes && (
          <div className="col" style={{ gap: 10 }}>
            {compareRes.model_a.outputs.map((outA: any, idx: number) => {
              const outB = compareRes.model_b.outputs[idx];
              return (
                <div key={idx} className="grid-2">
                  <div className="code-box">
                    <div style={{ color: 'var(--accent)', marginBottom: 6 }}>Modell A — Prompt: {outA.prompt} ({outA.elapsed_sec}s)</div>
                    {outA.response}
                  </div>
                  <div className="code-box">
                    <div style={{ color: 'var(--accent-2)', marginBottom: 6 }}>Modell B — Prompt: {outB.prompt} ({outB.elapsed_sec}s)</div>
                    {outB.response}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};
