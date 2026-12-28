import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Activity, AlertCircle, Loader2, Menu, SendHorizontal } from 'lucide-react';
import ChatMessage from '../components/ChatMessage';
import Sidebar from '../components/Sidebar';
import WelcomeScreen from '../components/WelcomeScreen';
import {
  deleteDocument,
  fetchDocuments,
  fetchHealth,
  sendChatMessage,
  triggerSeedIndexing,
  uploadDocument,
} from '../services/api';

function makeId(prefix = 'msg') {
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

export default function ChatPage() {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [health, setHealth] = useState(null);
  const [documents, setDocuments] = useState([]);
  const [totalDocuments, setTotalDocuments] = useState(0);
  const [totalChunks, setTotalChunks] = useState(0);
  const [docsLoading, setDocsLoading] = useState(true);
  const [docsError, setDocsError] = useState('');
  const [seeding, setSeeding] = useState(false);

  const [uploadState, setUploadState] = useState({
    uploading: false,
    progress: 0,
    stage: '',
    type: '',
    message: '',
  });

  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [isGenerating, setIsGenerating] = useState(false);

  const messagesEndRef = useRef(null);
  const textareaRef = useRef(null);

  const loadSystemState = useCallback(async () => {
    setDocsLoading(true);
    setDocsError('');
    try {
      const healthData = await fetchHealth();
      setHealth(healthData);
      setTotalDocuments(healthData.document_count ?? 0);
      setTotalChunks(healthData.chunk_count ?? 0);

      if (healthData.database_connected) {
        const docsData = await fetchDocuments();
        setDocuments(docsData.documents || []);
        setTotalDocuments(docsData.total_documents ?? 0);
        setTotalChunks(docsData.total_chunks ?? 0);
      } else {
        setDocuments([]);
        setDocsError(
          healthData.database_message ||
            'The knowledge base is temporarily unavailable. Check DATABASE_URL configuration.'
        );
      }
    } catch (err) {
      setDocsError(err.message || 'Unable to connect to the backend API.');
    } finally {
      setDocsLoading(false);
    }
  }, []);

  useEffect(() => {
    loadSystemState();
  }, [loadSystemState]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [messages, isGenerating]);

  // Auto-resize textarea cleanly
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }, [input]);

  const handleUploadFile = async (file) => {
    setUploadState({
      uploading: true,
      progress: 8,
      stage: 'Uploading...',
      type: '',
      message: '',
    });

    try {
      const result = await uploadDocument(file, (pct) => {
        setUploadState((prev) => ({
          ...prev,
          progress: pct < 100 ? pct : 95,
          stage: pct < 100 ? `Uploading ${pct}%...` : 'Extracting & indexing...',
        }));
      });

      setUploadState({
        uploading: false,
        progress: 100,
        stage: '',
        type: 'success',
        message: result.message || `'${file.name}' indexed successfully.`,
      });
      await loadSystemState();
    } catch (err) {
      setUploadState({
        uploading: false,
        progress: 0,
        stage: '',
        type: 'error',
        message: err.message || 'Document upload failed.',
      });
    }
  };

  const handleDeleteDocument = async (documentId) => {
    try {
      const result = await deleteDocument(documentId);
      setUploadState({
        uploading: false,
        progress: 0,
        stage: '',
        type: 'success',
        message: result.message || 'Document deleted.',
      });
      await loadSystemState();
    } catch (err) {
      setUploadState({
        uploading: false,
        progress: 0,
        stage: '',
        type: 'error',
        message: err.message || 'Failed to delete document.',
      });
    }
  };

  const handleRetrySeed = async () => {
    setSeeding(true);
    try {
      const res = await triggerSeedIndexing();
      setUploadState({
        uploading: false,
        progress: 0,
        stage: '',
        type: res.status === 'error' ? 'error' : 'success',
        message: res.message,
      });
      await loadSystemState();
    } catch (err) {
      setUploadState({
        uploading: false,
        progress: 0,
        stage: '',
        type: 'error',
        message: err.message || 'Failed to index seed documents.',
      });
    } finally {
      setSeeding(false);
    }
  };

  const handleNewChat = () => {
    setMessages([]);
    setInput('');
    setSidebarOpen(false);
    textareaRef.current?.focus();
  };

  const buildHistoryPayload = (existingMessages) => {
    return existingMessages
      .filter((m) => !m.isError && (m.role === 'user' || m.role === 'assistant'))
      .slice(-6)
      .map((m) => ({ role: m.role, content: m.content }));
  };

  const submitQuestion = async (rawQuestion, options = {}) => {
    const question = rawQuestion.trim();
    if (!question || isGenerating) return;

    const { isRetry = false, retryErrorId = null, baseMessages = messages } = options;

    let workingMessages = baseMessages;
    if (isRetry && retryErrorId) {
      workingMessages = baseMessages.filter((m) => m.id !== retryErrorId);
      setMessages(workingMessages);
    } else {
      const userMsg = {
        id: makeId('user'),
        role: 'user',
        content: question,
      };
      workingMessages = [...baseMessages, userMsg];
      setMessages(workingMessages);
      setInput('');
    }

    setIsGenerating(true);

    try {
      // Send only prior turns as optional non-authoritative context
      const historyForApi = buildHistoryPayload(
        isRetry ? workingMessages.slice(0, -1) : baseMessages
      );
      const data = await sendChatMessage(question, historyForApi);
      const assistantMsg = {
        id: makeId('assistant'),
        role: 'assistant',
        content: data.answer,
        sources: data.sources || [],
        sourceFilenames: data.source_filenames || [],
        retrieval: data.retrieval || null,
      };
      setMessages((prev) => [...prev, assistantMsg]);
    } catch (err) {
      // Preserve the user's question and show a clear retry action
      setInput(question);
      const errorMsg = {
        id: makeId('err'),
        role: 'assistant',
        isError: true,
        content: err.message || 'An error occurred while communicating with the RAG backend.',
        failedQuestion: question,
      };
      setMessages((prev) => [...prev, errorMsg]);
    } finally {
      setIsGenerating(false);
    }
  };

  const handleRetryError = (errorMessage) => {
    if (!errorMessage.failedQuestion || isGenerating) return;
    submitQuestion(errorMessage.failedQuestion, {
      isRetry: true,
      retryErrorId: errorMessage.id,
      baseMessages: messages,
    });
  };

  const handleKeyDown = (event) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      submitQuestion(input);
    }
  };

  const systemReady = Boolean(health?.database_connected && health?.ai_provider_configured);

  return (
    <div className="app-shell">
      <Sidebar
        isOpen={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
        documents={documents}
        totalDocuments={totalDocuments}
        totalChunks={totalChunks}
        docsLoading={docsLoading}
        docsError={docsError}
        health={health}
        uploadState={uploadState}
        onUploadFile={handleUploadFile}
        onDeleteDocument={handleDeleteDocument}
        onNewChat={handleNewChat}
        onRefresh={loadSystemState}
        onRetrySeed={handleRetrySeed}
        seeding={seeding}
      />

      <main className="chat-main">
        <header className="top-bar">
          <div className="top-bar-left">
            <button
              type="button"
              className="icon-btn mobile-only"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open sidebar"
            >
              <Menu size={20} />
            </button>
            <div className="top-bar-title">
              <span className="header-brand">PlantPulse AI</span>
              <span className="header-divider" aria-hidden="true">·</span>
              <span className="header-tagline">Document-Grounded Knowledge Assistant</span>
            </div>
          </div>

          <div className="top-bar-right">
            <div className={`status-pill ${systemReady ? 'ready' : 'degraded'}`}>
              <span className={`status-dot ${systemReady ? 'online' : 'warn'}`} />
              <span>
                {!health
                  ? 'Connecting...'
                  : systemReady
                    ? `RAG Ready · ${totalDocuments} docs`
                    : 'Setup Required'}
              </span>
            </div>
          </div>
        </header>

        {health && !systemReady && (
          <div className="config-banner" role="alert">
            <AlertCircle size={16} />
            <span>
              {!health.database_connected && !health.ai_provider_configured
                ? 'Backend running in setup mode: configure DATABASE_URL (Supabase pgvector) and GEMINI_API_KEY in .env to enable indexing and grounded chat.'
                : !health.database_connected
                  ? `Knowledge base unavailable: ${health.database_message}`
                  : 'GEMINI_API_KEY is missing. Add your Google Gemini API key to .env to enable embeddings and grounded answers.'}
            </span>
          </div>
        )}

        <div className="chat-scroll-area">
          {messages.length === 0 ? (
            <WelcomeScreen
              onSelectQuestion={(question) => submitQuestion(question)}
              disabled={isGenerating}
            />
          ) : (
            <div className="messages-container">
              {messages.map((message) => (
                <ChatMessage
                  key={message.id}
                  message={message}
                  onRetry={handleRetryError}
                />
              ))}

              {isGenerating && (
                <div className="message-row assistant" aria-live="polite">
                  <div className="avatar assistant" aria-hidden="true">
                    <Activity size={15} />
                  </div>
                  <div className="message-bubble assistant loading-bubble">
                    <Loader2 size={16} className="spin" />
                    <div className="loading-text">
                      <strong>Searching knowledge base...</strong>
                      <span>Retrieving relevant document chunks and generating a grounded answer</span>
                    </div>
                  </div>
                </div>
              )}

              <div ref={messagesEndRef} />
            </div>
          )}
        </div>

        <footer className="composer-container">
          <form
            className="composer-box"
            onSubmit={(e) => {
              e.preventDefault();
              submitQuestion(input);
            }}
          >
            <textarea
              ref={textareaRef}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Ask a question about your indexed documents..."
              rows={1}
              maxLength={2000}
              disabled={isGenerating}
              aria-label="Ask a question"
            />
            <button
              type="submit"
              className="send-btn"
              disabled={!input.trim() || isGenerating}
              aria-label="Send message"
            >
              {isGenerating ? <Loader2 size={17} className="spin" /> : <SendHorizontal size={17} />}
            </button>
          </form>
          <p className="composer-footnote">
            Press <kbd>Enter</kbd> to send · <kbd>Shift + Enter</kbd> for a new line · Every answer retrieves from indexed documents.
          </p>
        </footer>
      </main>
    </div>
  );
}
