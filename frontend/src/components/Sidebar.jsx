import React, { useRef, useState } from 'react';
import {
  Activity,
  AlertCircle,
  CheckCircle2,
  Database,
  FileSpreadsheet,
  FileText,
  Info,
  Layers,
  Loader2,
  MessageSquarePlus,
  RefreshCw,
  Trash2,
  Upload,
  X,
} from 'lucide-react';

const ACCEPTED_TYPES = '.pdf,.docx,.txt,.md,.csv';

function formatBytes(bytes) {
  if (!bytes || bytes <= 0) return '0 B';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function getFileIcon(fileType) {
  if (fileType === 'csv') {
    return <FileSpreadsheet size={15} className="doc-icon csv" />;
  }
  return <FileText size={15} className={`doc-icon ${fileType || 'txt'}`} />;
}

export default function Sidebar({
  isOpen,
  onClose,
  documents,
  totalDocuments,
  totalChunks,
  docsLoading,
  docsError,
  health,
  uploadState,
  onUploadFile,
  onDeleteDocument,
  onNewChat,
  onRefresh,
  onRetrySeed,
  seeding,
}) {
  const fileInputRef = useRef(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState(null);
  const [deletingId, setDeletingId] = useState(null);
  const [isDragging, setIsDragging] = useState(false);

  const handleFileChange = (event) => {
    const file = event.target.files?.[0];
    if (file) {
      onUploadFile(file);
    }
    // Reset input so re-selecting the same file still triggers onChange
    event.target.value = '';
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setIsDragging(false);
    const file = event.dataTransfer.files?.[0];
    if (file) {
      onUploadFile(file);
    }
  };

  const handleDeleteConfirm = async (docId) => {
    setDeletingId(docId);
    try {
      await onDeleteDocument(docId);
    } finally {
      setDeletingId(null);
      setConfirmDeleteId(null);
    }
  };

  const dbConnected = Boolean(health?.database_connected);
  const aiConfigured = Boolean(health?.ai_provider_configured);
  const seedStatus = health?.seed_status;
  const ragReady = dbConnected && aiConfigured;

  return (
    <>
      {isOpen && <div className="sidebar-backdrop" onClick={onClose} aria-hidden="true" />}
      <aside className={`sidebar ${isOpen ? 'open' : ''}`} aria-label="Knowledge base sidebar">
        <div className="sidebar-header">
          <div className="brand">
            <div className="brand-mark" aria-hidden="true">
              <Activity size={18} strokeWidth={2.3} />
            </div>
            <div className="brand-text">
              <span className="brand-name">PlantPulse AI</span>
              <span className="brand-sub">Knowledge Assistant</span>
            </div>
          </div>
          <button
            type="button"
            className="icon-btn mobile-only"
            onClick={onClose}
            aria-label="Close sidebar"
          >
            <X size={18} />
          </button>
        </div>

        <button type="button" className="new-chat-btn" onClick={onNewChat}>
          <MessageSquarePlus size={16} />
          <span>New Chat</span>
        </button>

        {/* Knowledge Base Metrics */}
        <div className="sidebar-stats">
          <div className="stat-card">
            <div className="stat-label">
              <FileText size={13} />
              <span>Documents</span>
            </div>
            <div className="stat-value">{totalDocuments}</div>
          </div>
          <div className="stat-card">
            <div className="stat-label">
              <Layers size={13} />
              <span>Chunks</span>
            </div>
            <div className="stat-value">{totalChunks}</div>
          </div>
        </div>

        {/* Upload Section */}
        <div className="sidebar-section">
          <div className="section-header">
            <span className="section-title">Documents</span>
            <button
              type="button"
              className="icon-btn small"
              onClick={onRefresh}
              title="Refresh documents and status"
              aria-label="Refresh documents"
            >
              <RefreshCw size={13} className={docsLoading ? 'spin' : ''} />
            </button>
          </div>

          <div
            className={`upload-dropzone ${isDragging ? 'dragging' : ''} ${uploadState.uploading ? 'busy' : ''}`}
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept={ACCEPTED_TYPES}
              onChange={handleFileChange}
              className="sr-only"
              disabled={uploadState.uploading}
            />
            <button
              type="button"
              className="upload-btn"
              onClick={() => fileInputRef.current?.click()}
              disabled={uploadState.uploading}
            >
              {uploadState.uploading ? (
                <>
                  <Loader2 size={15} className="spin" />
                  <span>{uploadState.stage || 'Processing...'}</span>
                </>
              ) : (
                <>
                  <Upload size={15} />
                  <span>Upload Document</span>
                </>
              )}
            </button>
            <span className="upload-hint">PDF, DOCX, TXT, MD, CSV · Max 15 MB</span>

            {uploadState.uploading && (
              <div className="progress-track" role="progressbar" aria-valuenow={uploadState.progress} aria-valuemin={0} aria-valuemax={100}>
                <div className="progress-fill" style={{ width: `${Math.max(12, uploadState.progress)}%` }} />
              </div>
            )}
          </div>

          {uploadState.message && (
            <div className={`inline-notice ${uploadState.type === 'error' ? 'error' : 'success'}`} role="status">
              {uploadState.type === 'error' ? <AlertCircle size={14} /> : <CheckCircle2 size={14} />}
              <span>{uploadState.message}</span>
            </div>
          )}
        </div>

        {/* Indexed Document List */}
        <div className="documents-list-wrapper">
          {docsLoading && documents.length === 0 ? (
            <div className="sidebar-empty">
              <Loader2 size={16} className="spin" />
              <span>Loading indexed documents...</span>
            </div>
          ) : docsError ? (
            <div className="inline-notice error">
              <AlertCircle size={14} />
              <span>{docsError}</span>
            </div>
          ) : documents.length === 0 ? (
            <div className="sidebar-empty">
              <span>No documents indexed yet. Upload a file or configure Supabase + Gemini to load the seed knowledge base.</span>
            </div>
          ) : (
            <ul className="doc-list">
              {documents.map((doc) => {
                const isConfirming = confirmDeleteId === doc.id;
                const isDeleting = deletingId === doc.id;
                return (
                  <li key={doc.id} className="doc-item">
                    <div className="doc-main">
                      {getFileIcon(doc.file_type)}
                      <div className="doc-meta">
                        <div className="doc-name" title={doc.filename}>
                          {doc.filename}
                        </div>
                        <div className="doc-details">
                          <span className="badge subtle">{doc.file_type.toUpperCase()}</span>
                          {doc.is_seed && <span className="badge seed">Seed</span>}
                          {doc.status === 'needs_reindex' ? (
                            <span
                              className="badge warn"
                              title={doc.metadata?.reindex_reason || 'Please re-upload this document to generate Gemini embeddings.'}
                            >
                              Re-upload required
                            </span>
                          ) : (
                            <span>{doc.chunk_count} chunks</span>
                          )}
                          {doc.page_count ? <span>· {doc.page_count}p</span> : null}
                          <span>· {formatBytes(doc.file_size_bytes)}</span>
                        </div>
                      </div>
                    </div>

                    {isConfirming ? (
                      <div className="doc-confirm">
                        <button
                          type="button"
                          className="confirm-del-btn"
                          onClick={() => handleDeleteConfirm(doc.id)}
                          disabled={isDeleting}
                          aria-label={`Confirm delete ${doc.filename}`}
                        >
                          {isDeleting ? <Loader2 size={12} className="spin" /> : 'Delete'}
                        </button>
                        <button
                          type="button"
                          className="cancel-del-btn"
                          onClick={() => setConfirmDeleteId(null)}
                          disabled={isDeleting}
                        >
                          Cancel
                        </button>
                      </div>
                    ) : (
                      <button
                        type="button"
                        className="icon-btn delete-btn"
                        onClick={() => setConfirmDeleteId(doc.id)}
                        title={`Delete ${doc.filename}`}
                        aria-label={`Delete ${doc.filename}`}
                      >
                        <Trash2 size={14} />
                      </button>
                    )}
                  </li>
                );
              })}
            </ul>
          )}
        </div>

        {/* RAG System Status */}
        <div className="sidebar-footer">
          <div className="status-card">
            <div className="status-card-header">
              <div className="status-title">
                <Database size={13} />
                <span>RAG System Status</span>
              </div>
              <span className={`status-dot ${ragReady ? 'online' : 'warn'}`} />
            </div>

            <div className="status-rows">
              <div className="status-row">
                <span>Vector DB</span>
                <span className={dbConnected ? 'text-teal' : 'text-amber'}>
                  {dbConnected ? 'Connected' : 'Unavailable'}
                </span>
              </div>
              <div className="status-row">
                <span>AI Provider</span>
                <span className={aiConfigured ? 'text-teal' : 'text-amber'}>
                  {aiConfigured ? 'Gemini (Configured)' : 'Gemini (Missing Key)'}
                </span>
              </div>
              {health?.chat_model && (
                <div className="status-row">
                  <span>Chat Model</span>
                  <span className="mono">{health.chat_model}</span>
                </div>
              )}
              {health?.embedding_model && (
                <div className="status-row">
                  <span>Embeddings</span>
                  <span className="mono">
                    {health.embedding_model}
                    {health.embedding_dimension ? ` (${health.embedding_dimension}d)` : ''}
                  </span>
                </div>
              )}
            </div>

            {seedStatus && (
              <div className="seed-status-box">
                <div className="seed-status-text">
                  <span className="seed-label">Seed Index:</span>{' '}
                  <span className={`seed-state ${seedStatus.state}`}>{seedStatus.state}</span>
                </div>
                <p className="seed-message">{seedStatus.message}</p>
                {Array.isArray(seedStatus.reupload_required_files) && seedStatus.reupload_required_files.length > 0 && (
                  <p className="seed-message text-amber">
                    Re-upload needed: {seedStatus.reupload_required_files.join(', ')}
                  </p>
                )}
                {(seedStatus.state === 'error' || seedStatus.state === 'partial' || (seedStatus.state === 'skipped' && ragReady)) && (
                  <button
                    type="button"
                    className="retry-seed-btn"
                    onClick={onRetrySeed}
                    disabled={seeding}
                  >
                    {seeding ? <Loader2 size={12} className="spin" /> : <RefreshCw size={12} />}
                    <span>{seeding ? 'Indexing seed docs...' : 'Index seed documents'}</span>
                  </button>
                )}
              </div>
            )}
          </div>

          <div className="about-box">
            <div className="about-header">
              <Info size={13} />
              <span>About</span>
            </div>
            <p>
              PlantPulse AI answers questions using Google Gemini embeddings and Supabase pgvector
              similarity search. Every response is grounded strictly in retrieved documents.
            </p>
          </div>
        </div>
      </aside>
    </>
  );
}
