const API_BASE = '/api';

async function parseError(response, fallbackMessage) {
  try {
    const data = await response.json();
    if (typeof data?.detail === 'string' && data.detail.trim()) {
      return data.detail;
    }
    if (Array.isArray(data?.detail) && data.detail.length > 0) {
      return data.detail.map((d) => d.msg || String(d)).join(' ');
    }
    if (typeof data?.message === 'string' && data.message.trim()) {
      return data.message;
    }
  } catch {
    // Response wasn't JSON; fall back to status text
  }
  return fallbackMessage || `Request failed with status ${response.status}.`;
}

export async function fetchHealth() {
  const response = await fetch(`${API_BASE}/health`);
  if (!response.ok) {
    throw new Error(await parseError(response, 'Unable to check system health.'));
  }
  return response.json();
}

export async function fetchDocuments() {
  const response = await fetch(`${API_BASE}/documents`);
  if (!response.ok) {
    throw new Error(await parseError(response, 'Unable to load indexed documents.'));
  }
  return response.json();
}

export function uploadDocument(file, onProgress, replace = false) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const formData = new FormData();
    formData.append('file', file);
    formData.append('replace', String(replace));

    xhr.open('POST', `${API_BASE}/documents/upload`);

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && typeof onProgress === 'function') {
        const percent = Math.round((event.loaded / event.total) * 100);
        onProgress(percent);
      }
    };

    xhr.onload = () => {
      try {
        const data = JSON.parse(xhr.responseText || '{}');
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(data);
        } else {
          reject(new Error(data?.detail || `Upload failed with status ${xhr.status}.`));
        }
      } catch {
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve({ status: 'indexed', message: 'Document uploaded successfully.' });
        } else {
          reject(new Error(`Upload failed with status ${xhr.status}.`));
        }
      }
    };

    xhr.onerror = () => {
      reject(new Error('Network error while uploading the document. Check backend connectivity.'));
    };

    xhr.send(formData);
  });
}

export async function deleteDocument(documentId) {
  const response = await fetch(`${API_BASE}/documents/${encodeURIComponent(documentId)}`, {
    method: 'DELETE',
  });
  if (!response.ok) {
    throw new Error(await parseError(response, 'Unable to delete document.'));
  }
  return response.json();
}

export async function triggerSeedIndexing() {
  const response = await fetch(`${API_BASE}/documents/seed`, {
    method: 'POST',
  });
  if (!response.ok) {
    throw new Error(await parseError(response, 'Unable to trigger seed document indexing.'));
  }
  return response.json();
}

export async function sendChatMessage(question, history = []) {
  const response = await fetch(`${API_BASE}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      question,
      history: history.map((msg) => ({ role: msg.role, content: msg.content })),
    }),
  });
  if (!response.ok) {
    throw new Error(await parseError(response, 'Failed to generate a grounded response.'));
  }
  return response.json();
}
