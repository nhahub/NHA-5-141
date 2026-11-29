import React from 'react';
import Icon from '../components/Icons.jsx';
import { CONCEPTS } from '../data/questionBank.js';
import { DEMO_MODE } from '../services/api.js';

export default function Learning({ onStart }) {
  return (
    <div className="page-stack">
      <div className="page-title-row"><div><span className="section-kicker">COURSE CONTENT</span><h1>Learning Paths</h1><p>Explore the concepts currently available in the Adaptive Tutor prototype.</p></div><span className="demo-pill">Prototype content</span></div>
      <div className="learning-list">
        {CONCEPTS.map((item, index) => (
          <article className="learning-row" key={item.id}>
            <div className="learning-number">0{index + 1}</div>
            <div className="learning-info"><span className="concept-id">{item.id}</span><h3>{item.title}</h3><p>{item.description}</p></div>
            <div className="learning-level"><span className="level-dot" />{item.level} · {DEMO_MODE ? `${item.questionCount} demo questions` : 'Server-selected questions'}</div>
            <button className="button button-outline" onClick={() => onStart(item.id)}>Start learning <Icon name="arrow" size={17} /></button>
          </article>
        ))}
      </div>
      <div className="info-note"><Icon name="shield" size={19} /><p>Demo questions rotate from a concept-specific question bank and are not fixed to one prompt. Live mode will request a fresh question from the Python backend and project dataset.</p></div>
    </div>
  );
}
