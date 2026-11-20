import React from 'react';
import { TrainingMetric } from '../api';

interface Props {
  metrics: TrainingMetric[];
  height?: number;
}

export const LossChart: React.FC<Props> = ({ metrics, height = 210 }) => {
  const valid = metrics.filter((m) => m.train_loss !== null && Number.isFinite(m.train_loss));
  if (valid.length < 2) {
    return (
      <div className="code-box" style={{ textAlign: 'center', color: 'var(--text-2)', padding: 36 }}>
        Noch keine Trainingskurve vorhanden — starte ein Training, um Live-Loss &amp; Perplexity zu sehen.
      </div>
    );
  }

  const width = 680;
  const padL = 46;
  const padR = 16;
  const padT = 16;
  const padB = 26;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const steps = valid.map((m) => m.step);
  const trainVals = valid.map((m) => m.train_loss as number);
  const valPoints = valid.filter((m) => m.val_loss !== null);

  const minStep = Math.min(...steps);
  const maxStep = Math.max(...steps);
  const allLosses = [...trainVals, ...valPoints.map((m) => m.val_loss as number)];
  const minLoss = Math.min(...allLosses) * 0.95;
  const maxLoss = Math.max(...allLosses) * 1.05 + 1e-4;

  const xOf = (s: number) => padL + ((s - minStep) / Math.max(1, maxStep - minStep)) * plotW;
  const yOf = (v: number) => padT + (1 - (v - minLoss) / Math.max(1e-5, maxLoss - minLoss)) * plotH;

  const trainPath = valid.map((m, i) => `${i === 0 ? 'M' : 'L'} ${xOf(m.step).toFixed(1)} ${yOf(m.train_loss as number).toFixed(1)}`).join(' ');
  const valPath = valPoints.map((m, i) => `${i === 0 ? 'M' : 'L'} ${xOf(m.step).toFixed(1)} ${yOf(m.val_loss as number).toFixed(1)}`).join(' ');

  return (
    <svg viewBox={`0 0 ${width} ${height}`} style={{ width: '100%', height, background: 'var(--bg-0)', borderRadius: 8, border: '1px solid var(--border)' }}>
      {[0, 0.25, 0.5, 0.75, 1].map((t) => {
        const y = padT + t * plotH;
        const val = maxLoss - t * (maxLoss - minLoss);
        return (
          <g key={t}>
            <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#1e2b42" strokeWidth="1" />
            <text x={4} y={y + 4} fill="#8a9bb8" fontSize="10">{val.toFixed(2)}</text>
          </g>
        );
      })}
      <path d={trainPath} fill="none" stroke="#38bdf8" strokeWidth="2.2" />
      {valPoints.length >= 2 && <path d={valPath} fill="none" stroke="#34d399" strokeWidth="2.2" strokeDasharray="5 3" />}
      {valPoints.map((m) => (
        <circle key={m.step} cx={xOf(m.step)} cy={yOf(m.val_loss as number)} r="3.5" fill="#34d399" />
      ))}
      <text x={padL} y={height - 6} fill="#8a9bb8" fontSize="10">Step {minStep}</text>
      <text x={width - padR - 55} y={height - 6} fill="#8a9bb8" fontSize="10">Step {maxStep}</text>
      <text x={width - 170} y={14} fill="#38bdf8" fontSize="10">● Train-Loss</text>
      <text x={width - 92} y={14} fill="#34d399" fontSize="10">● Val-Loss</text>
    </svg>
  );
};
