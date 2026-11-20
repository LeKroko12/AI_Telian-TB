import React, { useState } from 'react';

const KEYWORDS = new Set([
  'def', 'class', 'return', 'import', 'from', 'as', 'if', 'elif', 'else', 'for', 'while',
  'try', 'except', 'finally', 'with', 'async', 'await', 'yield', 'lambda', 'True', 'False', 'None',
  'const', 'let', 'var', 'function', 'export', 'interface', 'type', 'new', 'throw', 'catch', 'fn', 'pub', 'struct',
]);

function highlightCodeLine(line: string): React.ReactNode[] {
  const parts: React.ReactNode[] = [];
  const tokenRe = /(#.*$|\/\/.*$|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b\d+(?:\.\d+)?\b|\b[A-Za-z_][A-Za-z0-9_]*\b)/g;
  let last = 0;
  let m: RegExpExecArray | null;
  let idx = 0;
  while ((m = tokenRe.exec(line)) !== null) {
    if (m.index > last) parts.push(line.slice(last, m.index));
    const tok = m[0];
    let cls = '';
    if (tok.startsWith('#') || tok.startsWith('//')) cls = 'tok-comment';
    else if (tok.startsWith('"') || tok.startsWith("'")) cls = 'tok-string';
    else if (/^\d/.test(tok)) cls = 'tok-number';
    else if (KEYWORDS.has(tok)) cls = 'tok-kw';
    if (cls) parts.push(<span key={idx++} className={cls}>{tok}</span>);
    else parts.push(tok);
    last = m.index + tok.length;
  }
  if (last < line.length) parts.push(line.slice(last));
  return parts;
}

const CodeBlock: React.FC<{ lang: string; code: string }> = ({ lang, code }) => {
  const [copied, setCopied] = useState(false);
  const copy = () => {
    navigator.clipboard?.writeText(code);
    setCopied(true);
    setTimeout(() => setCopied(false), 1600);
  };
  return (
    <div className="md-code-wrap">
      <div className="md-code-head">
        <span>{lang || 'code'}</span>
        <button className="btn sm" onClick={copy}>{copied ? 'Kopiert ✓' : 'Kopieren'}</button>
      </div>
      <pre className="md-code-body">
        {code.split('\n').map((ln, i) => (
          <div key={i}>{highlightCodeLine(ln)}</div>
        ))}
      </pre>
    </div>
  );
};

function renderInline(text: string): React.ReactNode[] {
  const nodes: React.ReactNode[] = [];
  const re = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*)/g;
  let last = 0;
  let m: RegExpExecArray | null;
  let k = 0;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) nodes.push(text.slice(last, m.index));
    const tok = m[0];
    if (tok.startsWith('`')) nodes.push(<code key={k++} className="md-inline-code">{tok.slice(1, -1)}</code>);
    else if (tok.startsWith('**')) nodes.push(<strong key={k++}>{tok.slice(2, -2)}</strong>);
    else if (tok.startsWith('*')) nodes.push(<em key={k++}>{tok.slice(1, -1)}</em>);
    last = m.index + tok.length;
  }
  if (last < text.length) nodes.push(text.slice(last));
  return nodes;
}

export const MarkdownMessage: React.FC<{ content: string }> = ({ content }) => {
  const segments: Array<{ type: 'text' | 'code'; lang?: string; body: string }> = [];
  const fenceRe = /```([a-zA-Z0-9_+-]*)\n?([\s\S]*?)```/g;
  let last = 0;
  let m: RegExpExecArray | null;
  while ((m = fenceRe.exec(content)) !== null) {
    if (m.index > last) segments.push({ type: 'text', body: content.slice(last, m.index) });
    segments.push({ type: 'code', lang: m[1] || 'text', body: m[2].replace(/\n$/, '') });
    last = m.index + m[0].length;
  }
  if (last < content.length) segments.push({ type: 'text', body: content.slice(last) });

  return (
    <div className="md-root">
      {segments.map((seg, sIdx) => {
        if (seg.type === 'code') {
          return <CodeBlock key={sIdx} lang={seg.lang || 'text'} code={seg.body} />;
        }
        return (
          <div key={sIdx}>
            {seg.body.split('\n').map((line, lIdx) => {
              if (!line.trim()) return <div key={lIdx} style={{ height: 6 }} />;
              if (line.startsWith('### ')) return <h4 key={lIdx} className="md-h">{renderInline(line.slice(4))}</h4>;
              if (line.startsWith('## ')) return <h3 key={lIdx} className="md-h">{renderInline(line.slice(3))}</h3>;
              if (line.startsWith('# ')) return <h2 key={lIdx} className="md-h">{renderInline(line.slice(2))}</h2>;
              if (/^[-*]\s+/.test(line)) return <div key={lIdx} className="md-li">• {renderInline(line.replace(/^[-*]\s+/, ''))}</div>;
              return <div key={lIdx}>{renderInline(line)}</div>;
            })}
          </div>
        );
      })}
    </div>
  );
};
