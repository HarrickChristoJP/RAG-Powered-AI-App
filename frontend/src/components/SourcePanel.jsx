import React, { useState } from 'react';
import { BookOpen, ChevronDown, ChevronRight, FileText, Hash } from 'lucide-react';

export default function SourcePanel({ sources }) {
  const [panelOpen, setPanelOpen] = useState(false);
  const [expandedCards, setExpandedCards] = useState({});

  if (!Array.isArray(sources) || sources.length === 0) {
    return null;
  }

  const toggleCard = (chunkId) => {
    setExpandedCards((prev) => ({ ...prev, [chunkId]: !prev[chunkId] }));
  };

  return (
    <div className="source-panel">
      <button
        type="button"
        className="source-panel-toggle"
        onClick={() => setPanelOpen((open) => !open)}
        aria-expanded={panelOpen}
      >
        <div className="source-toggle-left">
          <BookOpen size={14} />
          <span>
            {sources.length} Retrieved {sources.length === 1 ? 'Source' : 'Sources'}
          </span>
        </div>
        <div className="source-toggle-right">
          <span className="toggle-label">{panelOpen ? 'Hide' : 'Inspect'}</span>
          {panelOpen ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
        </div>
      </button>

      {!panelOpen && (
        <div className="source-chips">
          {Array.from(new Set(sources.map((s) => s.filename))).map((filename) => (
            <button
              key={filename}
              type="button"
              className="source-chip"
              onClick={() => setPanelOpen(true)}
            >
              <FileText size={11} />
              <span>{filename}</span>
            </button>
          ))}
        </div>
      )}

      {panelOpen && (
        <div className="source-cards">
          {sources.map((src, idx) => {
            const isExpanded = Boolean(expandedCards[src.chunk_id]);
            const scorePct = Math.max(0, Math.min(100, Math.round((src.similarity || 0) * 100)));
            return (
              <div key={`${src.chunk_id}-${idx}`} className="source-card">
                <button
                  type="button"
                  className="source-card-header"
                  onClick={() => toggleCard(src.chunk_id)}
                  aria-expanded={isExpanded}
                >
                  <div className="source-card-title">
                    <FileText size={14} className="source-file-icon" />
                    <span className="source-filename">{src.filename}</span>
                    {src.page_number !== null && src.page_number !== undefined && (
                      <span className="badge subtle">Page {src.page_number}</span>
                    )}
                    <span className="badge subtle">
                      <Hash size={10} />
                      Chunk {src.chunk_index}
                    </span>
                  </div>
                  <div className="source-score-group">
                    <span className="score-pill" title={`Cosine similarity: ${src.similarity}`}>
                      {Number(src.similarity).toFixed(3)} ({scorePct}%)
                    </span>
                    {isExpanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                  </div>
                </button>

                <div className="score-bar-track" aria-hidden="true">
                  <div className="score-bar-fill" style={{ width: `${scorePct}%` }} />
                </div>

                <div className={`source-excerpt ${isExpanded ? 'expanded' : 'collapsed'}`}>
                  <pre>{src.excerpt}</pre>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
