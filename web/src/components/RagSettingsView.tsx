import React, { useEffect, useState } from 'react';
import { api } from '../api';

export const RagSettingsView: React.FC<{ notify: (msg: string) => void; hardware: any }> = ({ notify, hardware }) => {
  const [collections, setCollections] = useState<any[]>([]);
  const [colName, setColName] = useState('default');
  const [indexPath, setIndexPath] = useState('.');
  const [searchQ, setSearchQ] = useState('');
  const [hits, setHits] = useState<any[]>([]);
  const [memories, setMemories] = useState<any[]>([]);
  const [memKey, setMemKey] = useState('');
  const [memContent, setMemContent] = useState('');

  const [settings, setSettings] = useState<any>(null);

  const load = async () => {
    const [cols, mems, cfg] = await Promise.all([
      api<any[]>('/api/rag/collections'),
      api<any[]>('/api/memories'),
      api<any>('/api/settings'),
    ]);
    setCollections(cols);
    setMemories(mems);
    setSettings(cfg);
  };

  useEffect(() => { load(); }, []);

  const runIndex = async () => {
    try {
      const res = await api<any>('/api/rag/index-path', {
        method: 'POST',
        body: JSON.stringify({ collection: colName, path: indexPath }),
      });
      notify(`Indexiert (${colName}): ${res.files_indexed} Dateien, ${res.chunks_added} Chunks.`);
      load();
    } catch (e: any) { notify(e.message); }
  };

  const uploadRag = async (file: File | null) => {
    if (!file) return;
    try {
      const fd = new FormData();
      fd.append('file', file);
      fd.append('collection', colName);
      const res = await api<any>('/api/rag/upload', { method: 'POST', body: fd });
      notify(`'${file.name}' ins RAG indexiert (${res.chunks_added} Chunks)!`);
      load();
    } catch (e: any) { notify(e.message); }
  };

  const runSearch = async () => {
    if (!searchQ.trim()) return;
    const res = await api<any>('/api/rag/search', {
      method: 'POST',
      body: JSON.stringify({ query: searchQ, top_k: 5 }),
    });
    setHits(res.results || []);
  };

  const saveMem = async () => {
    if (!memKey.trim() || !memContent.trim()) return;
    await api('/api/memories', { method: 'POST', body: JSON.stringify({ key: memKey, content: memContent }) });
    setMemKey('');
    setMemContent('');
    notify('Im lokalen Langzeitgedächtnis gespeichert!');
    load();
  };

  const saveSettings = async () => {
    if (!settings) return;
    await api('/api/settings', {
      method: 'PATCH',
      body: JSON.stringify({
        system_prompt: settings.system_prompt,
        workspace_dir: settings.workspace_dir,
        rag_top_k: Number(settings.rag_top_k),
        permissions: settings.permissions,
      }),
    });
    notify('Einstellungen & Sicherheitsregeln gespeichert!');
  };

  const hw = hardware?.hardware;

  return (
    <div className="col" style={{ gap: 16 }}>
      <div className="page-header">
        <div>
          <h2>Lokales RAG, Langzeitgedächtnis &amp; Kontrollzentrum</h2>
          <div className="subtitle">Hybrid-Suche (BM25 + N-Gram Vektoren + RRF) sowie vollständige Kontrolle über System-Prompt &amp; Agent-Berechtigungen</div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h3>Wissensdatenbank (RAG) indexieren</h3>
          <div className="row">
            <label>Collection<input value={colName} onChange={(e) => setColName(e.target.value)} style={{ width: 120 }} /></label>
            <label className="grow">Ordner oder Datei (PDF, Code, MD)<input value={indexPath} onChange={(e) => setIndexPath(e.target.value)} /></label>
            <button className="btn primary" style={{ alignSelf: 'flex-end' }} onClick={runIndex}>Indexieren</button>
          </div>
          <div className="row">
            <span style={{ fontSize: 12, color: 'var(--text-2)' }}>Oder Datei direkt ins RAG hochladen:</span>
            <input type="file" onChange={(e) => uploadRag(e.target.files?.[0] || null)} />
          </div>
          <table>
            <thead><tr><th>Collection</th><th>Dokumente</th><th>Chunks</th><th></th></tr></thead>
            <tbody>
              {collections.map((c) => (
                <tr key={c.id}>
                  <td><strong>{c.name}</strong></td>
                  <td>{c.doc_count}</td>
                  <td>{c.chunk_count}</td>
                  <td><button className="btn sm danger" onClick={async () => { await api(`/api/rag/collections/${c.id}`, { method: 'DELETE' }); load(); }}>×</button></td>
                </tr>
              ))}
            </tbody>
          </table>

          <h3>Hybrid-RAG Suche testen</h3>
          <div className="row">
            <input className="grow" value={searchQ} onChange={(e) => setSearchQ(e.target.value)} placeholder="Suchbegriff oder Code-Symbol..." onKeyDown={(e) => e.key === 'Enter' && runSearch()} />
            <button className="btn" onClick={runSearch}>Suchen</button>
          </div>
          {hits.map((h) => (
            <div key={h.chunk_id} className="code-box" style={{ maxHeight: 130 }}>
              <div style={{ color: 'var(--accent)', marginBottom: 4 }}>
                {h.title} ({h.collection}) · RRF={h.score} (BM25 #{h.bm25_rank ?? '-'} / Vec #{h.vector_rank ?? '-'})
              </div>
              {h.content}
            </div>
          ))}
        </div>

        <div className="card">
          <h3>Kontrollzentrum &amp; Agent-Berechtigungen</h3>
          {settings && (
            <div className="col" style={{ gap: 10 }}>
              <label>
                System-Prompt (volle Kontrolle ohne externe Einschränkungen)
                <textarea rows={4} value={settings.system_prompt} onChange={(e) => setSettings({ ...settings, system_prompt: e.target.value })} />
              </label>
              <label>
                Erlaubter Workspace-Ordner (Sandbox für Agent-Tools)
                <input value={settings.workspace_dir} onChange={(e) => setSettings({ ...settings, workspace_dir: e.target.value })} />
              </label>

              <div className="grid-2">
                {(['read', 'write', 'shell', 'memory'] as const).map((cat) => (
                  <label key={cat}>
                    Tool-Kategorie: <strong>{cat.toUpperCase()}</strong>
                    <select
                      value={settings.permissions[cat]}
                      onChange={(e) => setSettings({ ...settings, permissions: { ...settings.permissions, [cat]: e.target.value } })}
                    >
                      <option value="allow">Allow (Automatisch)</option>
                      <option value="ask">Ask (Freigabe mit Diff)</option>
                      <option value="deny">Deny (Blockiert)</option>
                    </select>
                  </label>
                ))}
              </div>

              <div className="row" style={{ justifyContent: 'space-between' }}>
                <label style={{ flexDirection: 'row', alignItems: 'center', gap: 6 }}>
                  <input
                    type="checkbox"
                    checked={settings.permissions.sandbox_strict}
                    onChange={(e) => setSettings({ ...settings, permissions: { ...settings.permissions, sandbox_strict: e.target.checked } })}
                  />
                  Strikte Workspace-Sandbox
                </label>
                <button className="btn primary" onClick={saveSettings}>Einstellungen speichern</button>
              </div>
            </div>
          )}

          <h3 style={{ marginTop: 8 }}>Langzeitgedächtnis ({memories.length})</h3>
          <div className="row">
            <input placeholder="Schlüssel (z. B. Stil)" value={memKey} onChange={(e) => setMemKey(e.target.value)} style={{ width: 140 }} />
            <input className="grow" placeholder="Fakt / Präferenz merken..." value={memContent} onChange={(e) => setMemContent(e.target.value)} />
            <button className="btn success" onClick={saveMem}>Merken</button>
          </div>
          {hw && (
            <div className="code-box" style={{ fontSize: 11.5 }}>
              GPU: {hw.gpu_name || 'CPU'} | CUDA: {hw.cuda_version || '-'} | VRAM: {hw.vram_free_gb}/{hw.vram_total_gb} GB frei | BF16: {hw.bf16_supported ? 'Ja' : 'Nein'} | RAM: {hw.ram_available_gb}/{hw.ram_total_gb} GB
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
