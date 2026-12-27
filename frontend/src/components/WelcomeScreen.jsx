import React from 'react';
import { Activity, ArrowUpRight, Database, FileCheck2, Search } from 'lucide-react';

const EXAMPLE_QUESTIONS = [
  'What is PlantPulse?',
  'What problem is PlantPulse designed to solve?',
  'What is the forecast horizon in the demonstration scenario?',
  'What is the critical demand threshold at PLANT-07?',
  'Which machine recorded 41 kW at 10:30?',
];

export default function WelcomeScreen({ onSelectQuestion, disabled }) {
  return (
    <div className="welcome-container">
      <div className="welcome-hero">
        <div className="welcome-logo" aria-hidden="true">
          <Activity size={26} strokeWidth={2.2} />
        </div>
        <h1>PlantPulse AI — Knowledge Assistant</h1>
        <p className="welcome-tagline">
          Ask questions. Discover insights. Ground every answer in your documents.
        </p>
        <p className="welcome-description">
          Welcome to PlantPulse AI. I can answer questions using the indexed PlantPulse
          documentation and demonstration knowledge base. Ask me anything about the project, its
          architecture, or the documented operational data.
        </p>
      </div>

      <div className="how-it-works" aria-label="How retrieval-augmented generation works">
        <div className="hiw-step">
          <Search size={15} className="hiw-icon" />
          <div>
            <strong>1. Retrieve</strong>
            <span>Vector similarity search finds relevant chunks in pgvector.</span>
          </div>
        </div>
        <div className="hiw-step">
          <Database size={15} className="hiw-icon" />
          <div>
            <strong>2. Ground</strong>
            <span>Only retrieved excerpts are supplied to the language model.</span>
          </div>
        </div>
        <div className="hiw-step">
          <FileCheck2 size={15} className="hiw-icon" />
          <div>
            <strong>3. Cite</strong>
            <span>Every answer includes source filenames, chunks, and scores.</span>
          </div>
        </div>
      </div>

      <div className="examples-section">
        <div className="examples-label">Suggested questions</div>
        <div className="examples-grid">
          {EXAMPLE_QUESTIONS.map((question) => (
            <button
              key={question}
              type="button"
              className="example-card"
              onClick={() => onSelectQuestion(question)}
              disabled={disabled}
            >
              <span>{question}</span>
              <ArrowUpRight size={15} className="example-arrow" />
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
