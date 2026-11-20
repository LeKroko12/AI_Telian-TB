import React, { useEffect, useState } from 'react';
import { api, Checkpoint, DatasetItem, TrainingMetric, wsUrl } from '../api';
import { LossChart } from './LossChart';

export const TrainingView: React.FC<{ notify: (msg: string) => void; hardware: any }> = ({ notify, hardware }) => {
  const [stage, setStage] = useState<'pretrain' | 'sft' | 'lora' | 'dpo'>('pretrain');
  const [preset, setPreset] = useState('nano');
  const [outputName, setOutputName] = useState('tlv-nano');
  const [steps, setSteps] = useState(100);
  const [seqLen, setSeqLen] = useState(256);
  const [batchSize, setBatchSize] = useState(4);
  const [gradAccum, setGradAccum] = useState(4);
  const [lr, setLr] = useState(0.0006);
  const [gradCkpt, setGradCkpt] = useState(false);
  const [loraRank, setLoraRank] = useState(8);
  const [dpoBeta, setDpoBeta] = useState(0.1);

  const [shards, setShards] = useState<any[]>([]);
  const [tokenizers, setTokenizers] = useState<any[]>([]);
  const [checkpoints, setCheckpoints] = useState<Checkpoint[]>([]);
  const [datasets, setDatasets] = useState<DatasetItem[]>([]);
  const [selectedShard, setSelectedShard] = useState('');
  const [selectedTok, setSelectedTok] = useState('');
  const [resumeFrom, setResumeFrom] = useState('');
  const [baseCkpt, setBaseCkpt] = useState('');
  const [selectedDataPath, setSelectedDataPath] = useState('');

  const [running, setRunning] = useState(false);
  const [liveMetrics, setLiveMetrics] = useState<TrainingMetric[]>([]);
  const [lastMetric, setLastMetric] = useState<any>(null);
  const [runs, setRuns] = useState<any[]>([]);

  const loadAll = async () => {
    const [sh, toks, mods, dss, rns, st] = await Promise.all([
      api<any[]>('/api/shards'),
      api<any[]>('/api/tokenizer/list'),
      api<any>('/api/models'),
      api<DatasetItem[]>('/api/datasets'),
      api<any[]>('/api/training/runs'),
      api<any>('/api/training/status'),
    ]);
    setShards(sh);
    setTokenizers(toks);
    setCheckpoints(mods.checkpoints || []);
    setDatasets(dss);
    setRuns(rns);
    setRunning(Boolean(st.running));
    if (st.last_metric) setLastMetric(st.last_metric);
    if (sh.length && !selectedShard) setSelectedShard(sh[0].path);
    if (toks.length && !selectedTok) setSelectedTok(toks[0].path);
    if (mods.checkpoints?.length && !baseCkpt) setBaseCkpt(mods.checkpoints[0].id);
  };

  useEffect(() => {
    loadAll();
    const ws = new WebSocket(wsUrl('/ws/training'));
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === 'metric') {
        setRunning(true);
        setLastMetric(msg.data);
        setLiveMetrics((prev) => [...prev.slice(-300), msg.data]);
      } else if (msg.type === 'finished') {
        setRunning(false);
        notify(`Training abgeschlossen! Checkpoint: ${msg.data.checkpoint?.id || ''}`);
        loadAll();
      } else if (msg.type === 'error') {
        setRunning(false);
        notify(`Trainingsfehler: ${msg.data.error}`);
        loadAll();
      }
    };
    return () => ws.close();
  }, []);

  const startTraining = async () => {
    try {
      setLiveMetrics([]);
      let config: any = {};
      if (stage === 'pretrain') {
        if (!selectedShard || !selectedTok) {
          notify('Bitte zuerst Tokenizer trainieren und Binary Shards bauen!');
          return;
        }
        config = {
          preset,
          output_name: outputName,
          shard_dir: selectedShard,
          tokenizer_path: selectedTok,
          resume_from: resumeFrom || null,
          steps,
          seq_len: seqLen,
          micro_batch_size: batchSize,
          grad_accum_steps: gradAccum,
          lr,
          gradient_checkpointing: gradCkpt,
          use_bf16: true,
        };
      } else if (stage === 'sft' || stage === 'lora') {
        const sftPaths = selectedDataPath
          ? [selectedDataPath]
          : datasets.filter((d) => d.kind === 'sft').map((d) => d.stored_path);
        config = {
          base_checkpoint_id: baseCkpt,
          dataset_paths: sftPaths,
          output_name: outputName,
          use_lora: stage === 'lora',
          lora_rank: loraRank,
          steps,
          max_seq_len: seqLen,
          micro_batch_size: batchSize,
          grad_accum_steps: gradAccum,
          lr,
          gradient_checkpointing: gradCkpt,
        };
      } else {
        const dpoPaths = selectedDataPath
          ? [selectedDataPath]
          : datasets.filter((d) => d.kind === 'dpo').map((d) => d.stored_path);
        config = {
          base_checkpoint_id: baseCkpt,
          dataset_paths: dpoPaths,
          include_db_feedback: true,
          output_name: outputName,
          beta: dpoBeta,
          use_lora: true,
          lora_rank: loraRank,
          steps,
          lr,
        };
      }
      await api('/api/training/start', { method: 'POST', body: JSON.stringify({ stage, config }) });
      setRunning(true);
      notify(`Training (${stage.toUpperCase()}) gestartet!`);
    } catch (e: any) {
      notify(e.message);
    }
  };

  const stopTraining = async () => {
    await api('/api/training/stop', { method: 'POST' });
    notify('Stopp-Signal gesendet — Checkpoint wird sauber gespeichert...');
  };

  const inspectRun = async (runId: string) => {
    const detail = await api<any>(`/api/training/runs/${runId}`);
    setLiveMetrics(detail.metrics || []);
  };

  const presets = hardware?.presets || {};
  const progressPct = lastMetric && lastMetric.total_steps ? Math.min(100, (lastMetric.step / lastMetric.total_steps) * 100) : 0;

  return (
    <div className="col" style={{ gap: 16 }}>
      <div className="page-header">
        <div>
          <h2>Training Studio (GPU / RTX 4070)</h2>
          <div className="subtitle">Volle Kontrolle über Pre-Training, SFT, From-Scratch LoRA und DPO-Alignment</div>
        </div>
        <div className="row">
          {(['pretrain', 'sft', 'lora', 'dpo'] as const).map((s) => (
            <button
              key={s}
              className={`btn sm ${stage === s ? 'primary' : ''}`}
              onClick={() => {
                setStage(s);
                setOutputName(`tlv-${s}`);
                setLr(s === 'pretrain' ? 0.0006 : s === 'dpo' ? 0.00005 : 0.0002);
              }}
            >
              {s === 'pretrain' ? '1. Pre-Training' : s === 'sft' ? '2. Full SFT' : s === 'lora' ? '3. LoRA SFT' : '4. DPO Alignment'}
            </button>
          ))}
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h3>Konfiguration ({stage.toUpperCase()})</h3>
          <div className="grid-2">
            <label>Ausgabe-Name<input value={outputName} onChange={(e) => setOutputName(e.target.value)} /></label>
            {stage === 'pretrain' ? (
              <label>
                Architektur-Preset
                <select value={preset} onChange={(e) => { setPreset(e.target.value); setGradCkpt(e.target.value !== 'nano'); }}>
                  {Object.entries(presets).map(([k, v]: any) => (
                    <option key={k} value={k}>{k} (~{(v.estimated_params / 1e6).toFixed(1)}M Params)</option>
                  ))}
                </select>
              </label>
            ) : (
              <label>
                Basis-Checkpoint
                <select value={baseCkpt} onChange={(e) => setBaseCkpt(e.target.value)}>
                  {checkpoints.map((c) => <option key={c.id} value={c.id}>{c.name} ({c.id} · {c.stage})</option>)}
                </select>
              </label>
            )}
          </div>

          {stage === 'pretrain' ? (
            <div className="col" style={{ gap: 10 }}>
              <div className="grid-2">
                <label>
                  Binary Shards
                  <select value={selectedShard} onChange={(e) => setSelectedShard(e.target.value)}>
                    {shards.map((s) => <option key={s.path} value={s.path}>{s.name} ({s.total_train_tokens.toLocaleString()} Tok)</option>)}
                  </select>
                </label>
                <label>
                  Tokenizer
                  <select value={selectedTok} onChange={(e) => setSelectedTok(e.target.value)}>
                    {tokenizers.map((t) => <option key={t.path} value={t.path}>{t.name} ({t.vocab_size})</option>)}
                  </select>
                </label>
              </div>
              <label>
                Weitertrainieren (Resume von Checkpoint — optional)
                <select value={resumeFrom} onChange={(e) => setResumeFrom(e.target.value)}>
                  <option value="">Neu von Grund auf starten (zufällige Gewichte)</option>
                  {checkpoints.filter((c) => c.stage === 'pretrain').map((c) => (
                    <option key={c.id} value={c.path}>
                      Resume: {c.name} ({c.id} · Step {c.step} · Loss {c.train_loss?.toFixed(3) ?? '-'})
                    </option>
                  ))}
                </select>
              </label>
            </div>
          ) : (
            <label>
              Datensatz (leer = alle passenden {stage === 'dpo' ? 'DPO-Daten + Chat-Feedback' : 'SFT-Daten'})
              <select value={selectedDataPath} onChange={(e) => setSelectedDataPath(e.target.value)}>
                <option value="">Alle passenden Datensätze verwenden</option>
                {datasets.map((d) => <option key={d.id} value={d.stored_path}>[{d.kind}] {d.name}</option>)}
              </select>
            </label>
          )}

          <div className="grid-3">
            <label>Steps<input type="number" min={1} value={steps} onChange={(e) => setSteps(Number(e.target.value))} /></label>
            <label>Kontext (Seq-Len)<input type="number" min={64} max={2048} step={64} value={seqLen} onChange={(e) => setSeqLen(Number(e.target.value))} /></label>
            <label>Lernrate (LR)<input type="number" step="0.00005" value={lr} onChange={(e) => setLr(Number(e.target.value))} /></label>
            <label>Micro-Batch<input type="number" min={1} max={32} value={batchSize} onChange={(e) => setBatchSize(Number(e.target.value))} /></label>
            <label>Grad-Accum<input type="number" min={1} max={64} value={gradAccum} onChange={(e) => setGradAccum(Number(e.target.value))} /></label>
            {(stage === 'lora' || stage === 'dpo') && (
              <label>LoRA-Rang<input type="number" min={2} max={64} value={loraRank} onChange={(e) => setLoraRank(Number(e.target.value))} /></label>
            )}
            {stage === 'dpo' && (
              <label>DPO-Beta<input type="number" step="0.05" value={dpoBeta} onChange={(e) => setDpoBeta(Number(e.target.value))} /></label>
            )}
          </div>

          <div className="row" style={{ justifyContent: 'space-between' }}>
            <label style={{ flexDirection: 'row', alignItems: 'center', gap: 6 }}>
              <input type="checkbox" checked={gradCkpt} onChange={(e) => setGradCkpt(e.target.checked)} />
              Gradient Checkpointing (spart VRAM)
            </label>
            <div className="row">
              {running ? (
                <button className="btn danger" onClick={stopTraining}>■ Stopp &amp; Speichern</button>
              ) : (
                <button className="btn primary" onClick={startTraining}>▶ Training starten</button>
              )}
            </div>
          </div>
        </div>

        <div className="card">
          <h3>
            Live-Metriken &amp; Loss-Kurve
            <span className={`pill ${running ? 'warn' : 'ok'}`}>{running ? 'Läuft...' : 'Bereit'}</span>
          </h3>
          {lastMetric && (
            <div className="col" style={{ gap: 8 }}>
              <div className="progress-bar"><div className="progress-fill" style={{ width: `${progressPct}%` }} /></div>
              <div className="row" style={{ fontSize: 12 }}>
                <span className="pill info">Step {lastMetric.step}/{lastMetric.total_steps}</span>
                <span className="pill">Loss: {lastMetric.train_loss}</span>
                <span className="pill">PPL: {lastMetric.perplexity}</span>
                <span className="pill ok">{lastMetric.tokens_per_sec} tok/s</span>
                <span className="pill warn">VRAM: {lastMetric.vram_gb} GB</span>
              </div>
            </div>
          )}
          <LossChart metrics={liveMetrics} />
        </div>
      </div>

      <div className="card">
        <h3>Trainingshistorie (Klick lädt Kurve)</h3>
        <table>
          <thead>
            <tr><th>Run-ID</th><th>Stage</th><th>Preset</th><th>Status</th><th>Steps</th><th>Train-Loss</th><th>Val-Loss</th><th>Checkpoint</th></tr>
          </thead>
          <tbody>
            {runs.map((r) => (
              <tr key={r.id} style={{ cursor: 'pointer' }} onClick={() => inspectRun(r.id)}>
                <td><code>{r.id}</code></td>
                <td><span className="pill info">{r.stage}</span></td>
                <td>{r.preset}</td>
                <td><span className={`pill ${r.status === 'completed' ? 'ok' : r.status === 'failed' ? 'danger' : 'warn'}`}>{r.status}</span></td>
                <td>{r.current_step}/{r.total_steps}</td>
                <td>{r.last_train_loss !== null ? r.last_train_loss.toFixed(4) : '-'}</td>
                <td>{r.last_val_loss !== null ? r.last_val_loss.toFixed(4) : '-'}</td>
                <td><code>{r.checkpoint_id || '-'}</code></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};
