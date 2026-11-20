import React, { useEffect, useState } from 'react';
import { api, DatasetItem } from '../api';

const TOKEN_COLORS = ['#1d4ed8', '#047857', '#6d28d9', '#b45309', '#be185d', '#0f766e'];

export const DataView: React.FC<{ notify: (msg: string) => void }> = ({ notify }) => {
  const [datasets, setDatasets] = useState<DatasetItem[]>([]);
  const [tokenizers, setTokenizers] = useState<any[]>([]);
  const [shards, setShards] = useState<any[]>([]);
  const [catalog, setCatalog] = useState<any[]>([]);
  const [sampleCounts, setSampleCounts] = useState<Record<string, number>>({});
  const [importPath, setImportPath] = useState('');
  const [importKind, setImportKind] = useState('pretrain');
  const [uploadKind, setUploadKind] = useState('pretrain');
  const [alsoRag, setAlsoRag] = useState(true);
  const [ragCol, setRagCol] = useState('eigene_daten');
  const [tokName, setTokName] = useState('tlv_bpe');
  const [vocabSize, setVocabSize] = useState(8192);
  const [inspectText, setInspectText] = useState('Hallo AI_LM_TLV! <|tool_call|>{"name": "list_dir"}<|/tool_call|> def sum(a, b): return a + b');
  const [inspectRes, setInspectRes] = useState<any>(null);
  const [shardName, setShardName] = useState('default');
  const [busy, setBusy] = useState(false);

  const refresh = async () => {
    const [ds, toks, sh, cat] = await Promise.all([
      api<DatasetItem[]>('/api/datasets'),
      api<any[]>('/api/tokenizer/list'),
      api<any[]>('/api/shards'),
      api<any[]>('/api/datasets/catalog'),
    ]);
    setDatasets(ds);
    setTokenizers(toks);
    setShards(sh);
    setCatalog(cat);
    setSampleCounts((prev) => {
      const next = { ...prev };
      for (const c of cat) if (!(c.id in next)) next[c.id] = c.default_samples;
      return next;
    });
  };

  useEffect(() => { refresh(); }, []);

  const runBootstrap = async () => {
    setBusy(true);
    try {
      await api('/api/datasets/bootstrap', { method: 'POST' });
      notify('Starter-Korpus (DE/EN/Code/Chat/Agent/DPO) erstellt!');
      await refresh();
    } catch (e: any) { notify(e.message); }
    finally { setBusy(false); }
  };

  const fetchCorpus = async (packId: string) => {
    setBusy(true);
    notify(`Lade Korpus '${packId}' herunter — bitte kurz warten...`);
    try {
      const res = await api<any>('/api/datasets/fetch-corpus', {
        method: 'POST',
        body: JSON.stringify({ pack_id: packId, max_samples: sampleCounts[packId] }),
      });
      const mb = (res.bytes / (1024 * 1024)).toFixed(2);
      notify(`Korpus '${packId}' geladen: ${res.samples} Einträge (${mb} MB)!`);
      await refresh();
    } catch (e: any) { notify(`Download-Fehler: ${e.message}`); }
    finally { setBusy(false); }
  };

  const handleUpload = async (file: File | null) => {
    if (!file) return;
    setBusy(true);
    try {
      const fd = new FormData();
      fd.append('file', file);
      fd.append('kind', uploadKind);
      fd.append('also_index_rag', String(alsoRag));
      fd.append('rag_collection', ragCol);
      await api('/api/datasets/upload', { method: 'POST', body: fd });
      notify(`Datei '${file.name}' importiert${alsoRag ? ` & ins RAG (${ragCol}) indexiert` : ''}!`);
      await refresh();
    } catch (e: any) { notify(e.message); }
    finally { setBusy(false); }
  };

  const handleImportPath = async () => {
    if (!importPath.trim()) return;
    setBusy(true);
    try {
      await api('/api/datasets/import-path', {
        method: 'POST',
        body: JSON.stringify({
          path: importPath.trim(),
          kind: importKind,
          also_index_rag: alsoRag,
          rag_collection: ragCol,
        }),
      });
      setImportPath('');
      notify(`Lokaler Pfad importiert${alsoRag ? ` & ins RAG (${ragCol}) indexiert` : ''}!`);
      await refresh();
    } catch (e: any) { notify(e.message); }
    finally { setBusy(false); }
  };

  const trainTokenizer = async () => {
    setBusy(true);
    try {
      const res = await api<any>('/api/tokenizer/train', {
        method: 'POST',
        body: JSON.stringify({ name: tokName, vocab_size: vocabSize, min_frequency: 2 }),
      });
      notify(`Tokenizer '${res.name}' trainiert (${res.vocab_size} Tokens, ${res.merges_learned} Merges)!`);
      await refresh();
    } catch (e: any) { notify(e.message); }
    finally { setBusy(false); }
  };

  const runInspect = async () => {
    try {
      const res = await api<any>('/api/tokenizer/inspect', {
        method: 'POST',
        body: JSON.stringify({ text: inspectText }),
      });
      setInspectRes(res);
    } catch (e: any) { notify(e.message); }
  };

  const buildShards = async () => {
    setBusy(true);
    try {
      const res = await api<any>('/api/datasets/build-shards', {
        method: 'POST',
        body: JSON.stringify({ shard_name: shardName }),
      });
      notify(`Shards gebaut: ${res.total_train_tokens.toLocaleString()} Train-Tokens, ${res.total_val_tokens.toLocaleString()} Val-Tokens!`);
      await refresh();
    } catch (e: any) { notify(e.message); }
    finally { setBusy(false); }
  };

  return (
    <div className="col" style={{ gap: 16 }}>
      <div className="page-header">
        <div>
          <h2>Daten &amp; Byte-Level BPE Tokenizer Studio</h2>
          <div className="subtitle">Eigene PDFs/Code-Ordner einspeisen, freie DE/EN/Code/Chat-Korpora lokal laden, Tokenizer trainieren &amp; Binary Shards bauen</div>
        </div>
        <button className="btn primary" disabled={busy} onClick={runBootstrap}>⚡ Starter-Korpus erstellen</button>
      </div>

      <div className="card">
        <h3>Offene Trainings-Korpora herunterladen (100 % lokal gespeichert)</h3>
        <div className="grid-3">
          {catalog.map((c) => (
            <div key={c.id} className="tool-card col" style={{ justifyContent: 'space-between' }}>
              <div>
                <div className="row" style={{ justifyContent: 'space-between', marginBottom: 4 }}>
                  <strong>{c.name}</strong>
                  <span className="pill info">{c.kind}</span>
                </div>
                <div style={{ color: 'var(--text-2)', fontSize: 12 }}>{c.description}</div>
              </div>
              <div className="row" style={{ marginTop: 8, justifyContent: 'space-between' }}>
                <label style={{ flexDirection: 'row', alignItems: 'center', gap: 5 }}>
                  Anzahl:
                  <input
                    type="number"
                    min={20}
                    max={c.max_samples}
                    step={50}
                    value={sampleCounts[c.id] ?? c.default_samples}
                    onChange={(e) => setSampleCounts({ ...sampleCounts, [c.id]: Number(e.target.value) })}
                    style={{ width: 78, padding: '4px 6px' }}
                  />
                </label>
                <button className="btn sm primary" disabled={busy} onClick={() => fetchCorpus(c.id)}>Laden</button>
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h3>Eigene Dateien &amp; lokale Ordner (Training + RAG)</h3>
          <div className="row">
            <label style={{ flexDirection: 'row', alignItems: 'center', gap: 6 }}>
              <input type="checkbox" checked={alsoRag} onChange={(e) => setAlsoRag(e.target.checked)} />
              Gleichzeitig ins lokale RAG indexieren
            </label>
            {alsoRag && (
              <input value={ragCol} onChange={(e) => setRagCol(e.target.value)} placeholder="RAG-Collection" style={{ width: 140 }} />
            )}
          </div>
          <div className="row">
            <select value={uploadKind} onChange={(e) => setUploadKind(e.target.value)}>
              <option value="pretrain">Pre-Training (PDF/MD/TXT/Code)</option>
              <option value="sft">SFT (Chat &amp; Agent JSONL)</option>
              <option value="dpo">DPO (Präferenzpaare JSONL)</option>
            </select>
            <input type="file" onChange={(e) => handleUpload(e.target.files?.[0] || null)} />
          </div>
          <div className="row">
            <input className="grow" value={importPath} onChange={(e) => setImportPath(e.target.value)} placeholder="Lokaler Pfad, z. B. C:\Users\bened\Documents\MeineNotizen" />
            <select value={importKind} onChange={(e) => setImportKind(e.target.value)}>
              <option value="pretrain">Pre-Training</option>
              <option value="sft">SFT</option>
              <option value="dpo">DPO</option>
            </select>
            <button className="btn" disabled={busy} onClick={handleImportPath}>Importieren</button>
          </div>
        </div>

        <div className="card">
          <h3>Eigenen BPE-Tokenizer &amp; Binary Shards bauen</h3>
          <div className="row">
            <label className="grow">Tokenizer-Name<input value={tokName} onChange={(e) => setTokName(e.target.value)} /></label>
            <label>Vokabulargröße<input type="number" min={512} max={65536} step={512} value={vocabSize} onChange={(e) => setVocabSize(Number(e.target.value))} style={{ width: 110 }} /></label>
            <button className="btn primary" style={{ alignSelf: 'flex-end' }} disabled={busy} onClick={trainTokenizer}>Tokenizer trainieren</button>
          </div>
          <div className="row">
            <label className="grow">Shard-Name<input value={shardName} onChange={(e) => setShardName(e.target.value)} /></label>
            <button className="btn success" style={{ alignSelf: 'flex-end' }} disabled={busy} onClick={buildShards}>Binary Shards (.bin) bauen</button>
          </div>
          <div className="row" style={{ fontSize: 12, color: 'var(--text-2)' }}>
            <span>Tokenizer: {tokenizers.length}</span>
            <span>·</span>
            <span>Shard-Sets: {shards.map((s) => `${s.name} (${s.total_train_tokens.toLocaleString()} Tok)`).join(', ') || 'keine'}</span>
          </div>
        </div>
      </div>

      <div className="card">
        <h3>Live Tokenizer-Inspektor</h3>
        <div className="row">
          <textarea className="grow" rows={2} value={inspectText} onChange={(e) => setInspectText(e.target.value)} />
          <button className="btn primary" onClick={runInspect}>Tokenisieren</button>
        </div>
        {inspectRes && (
          <div className="col">
            <div className="row" style={{ fontSize: 12 }}>
              <span className="pill info">Vokabular: {inspectRes.vocab_size}</span>
              <span className="pill ok">Tokens: {inspectRes.token_count}</span>
              <span className="pill">Zeichen/Token: {inspectRes.chars_per_token}</span>
            </div>
            <div className="token-flow">
              {inspectRes.tokens.map((t: any, i: number) => (
                <span
                  key={i}
                  className="tok-chip"
                  style={{
                    background: t.is_special ? 'rgba(167,139,250,0.28)' : `${TOKEN_COLORS[i % TOKEN_COLORS.length]}33`,
                    borderColor: t.is_special ? '#a78bfa' : `${TOKEN_COLORS[i % TOKEN_COLORS.length]}88`,
                  }}
                >
                  <span>{t.text.replace(/\n/g, '↵').replace(/ /g, '·')}</span>
                  <small>#{t.id}</small>
                </span>
              ))}
            </div>
          </div>
        )}
      </div>

      <div className="card">
        <h3>Registrierte Datensätze ({datasets.length})</h3>
        <table>
          <thead>
            <tr><th>Name</th><th>Typ</th><th>Dateien</th><th>Zeichen</th><th>Tags</th><th>Aktion</th></tr>
          </thead>
          <tbody>
            {datasets.map((d) => (
              <tr key={d.id}>
                <td>{d.name}</td>
                <td><span className="pill info">{d.kind}</span></td>
                <td>{d.file_count}</td>
                <td>{d.char_count.toLocaleString()}</td>
                <td>{d.tags.join(', ')}</td>
                <td>
                  <button className="btn sm danger" onClick={async () => { await api(`/api/datasets/${d.id}`, { method: 'DELETE' }); refresh(); }}>Löschen</button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};
