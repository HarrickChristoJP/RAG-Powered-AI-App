import React from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { Activity, AlertTriangle, Clock, RotateCcw, Search, User } from 'lucide-react';
import SourcePanel from './SourcePanel';

export default function ChatMessage({ message, onRetry }) {
  const isUser = message.role === 'user';

  if (isUser) {
    return (
      <div className="message-row user">
        <div className="message-bubble user">
          <div className="message-text">{message.content}</div>
        </div>
        <div className="avatar user" aria-hidden="true">
          <User size={15} />
        </div>
      </div>
    );
  }

  if (message.isError) {
    return (
      <div className="message-row assistant">
        <div className="avatar assistant error" aria-hidden="true">
          <AlertTriangle size={15} />
        </div>
        <div className="message-bubble assistant error-bubble" role="alert">
          <div className="error-title">Unable to generate response</div>
          <p className="error-detail">{message.content}</p>
          {message.failedQuestion && (
            <div className="error-question-preview">
              Preserved question: <span>&ldquo;{message.failedQuestion}&rdquo;</span>
            </div>
          )}
          {onRetry && (
            <button
              type="button"
              className="retry-btn"
              onClick={() => onRetry(message)}
            >
              <RotateCcw size={13} />
              <span>Retry</span>
            </button>
          )}
        </div>
      </div>
    );
  }

  const retrieval = message.retrieval;
  const fallbackTriggered = Boolean(retrieval?.fallback_triggered);

  return (
    <div className="message-row assistant">
      <div className="avatar assistant" aria-hidden="true">
        <Activity size={15} />
      </div>
      <div className="message-bubble assistant">
        <div className="assistant-header">
          <span className="assistant-name">PlantPulse AI</span>
          {retrieval && (
            <div className="retrieval-meta">
              <span className={`meta-pill ${fallbackTriggered ? 'warn' : 'ok'}`}>
                <Search size={11} />
                {fallbackTriggered
                  ? 'No matching chunks'
                  : `${retrieval.chunks_retrieved} chunks retrieved`}
              </span>
              {typeof retrieval.latency_ms === 'number' && (
                <span className="meta-pill neutral">
                  <Clock size={11} />
                  {(retrieval.latency_ms / 1000).toFixed(2)}s
                </span>
              )}
            </div>
          )}
        </div>

        <div className="markdown-body">
          <ReactMarkdown remarkPlugins={[remarkGfm]}>{message.content}</ReactMarkdown>
        </div>

        <SourcePanel sources={message.sources} />
      </div>
    </div>
  );
}
