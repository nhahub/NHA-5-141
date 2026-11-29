import React from 'react';
import Icon from '../components/Icons.jsx';
import { CONCEPTS } from '../data/questionBank.js';
import { DEMO_MODE } from '../services/api.js';

const tones = ['mint', 'lime', 'soft', 'deep'];

export default function Dashboard({ onStart, onNavigate }) {
  return (
    <div className="page-stack">
      <section className="welcome-banner">
        <div className="welcome-copy">
          <span className="eyebrow eyebrow-light"><Icon name="spark" size={15} /> Your personal learning space</span>
          <h1>Welcome back! 👋</h1>
          <p>Learn at your own pace. Understand each idea, practice with changing questions, and take the next step with every attempt.</p>
          <button className="button button-light" onClick={onStart}>Start a new session <Icon name="arrow" size={18} /></button>
        </div>
        <div className="welcome-art" aria-hidden="true">
          <div className="art-orbit orbit-one" /><div className="art-orbit orbit-two" />
          <div className="art-book"><Icon name="bookOpen" size={58} /></div>
          <div className="art-spark spark-a">✦</div><div className="art-spark spark-b">✧</div>
        </div>
        <div className="banner-footnote">Prototype preview — progress values are not connected to a student account.</div>
      </section>

      <section className="stat-grid" aria-label="Learning overview">
        <div className="stat-card"><div className="stat-icon stat-green"><Icon name="bookOpen" /></div><div><span className="stat-label">Learning sessions</span><strong>—</strong><small>Session count appears after account integration.</small></div></div>
        <div className="stat-card"><div className="stat-icon stat-pale"><Icon name="chart" /></div><div><span className="stat-label">Learning progress</span><strong>—</strong><small>No learner progress is stored yet.</small></div></div>
        <div className="stat-card"><div className="stat-icon stat-soft"><Icon name="clock" /></div><div><span className="stat-label">Last session</span><strong>—</strong><small>Start your first session to see it here.</small></div></div>
      </section>

      <section className="section-block">
        <div className="section-heading">
          <div><span className="section-kicker">YOUR LEARNING PATH</span><h2>Available concepts</h2><p>Choose a concept and practice it step by step.</p></div>
          <button className="text-button" onClick={() => onNavigate('learning')}>View all concepts <Icon name="chevron" size={17} /></button>
        </div>
        <div className="concept-grid">
          {CONCEPTS.map((item, index) => (
            <article className="concept-card" key={item.id}>
              <div className={`concept-mark ${tones[index]}`}><Icon name="book" size={21} /></div>
              <div className="concept-id">{item.id}</div>
              <h3>{item.title}</h3>
              <p>{item.description}</p>
              <div className="concept-footer"><span>{DEMO_MODE ? `${item.questionCount} demo questions` : 'Server question pool'} · {item.level}</span><button onClick={() => onStart(item.id)} aria-label={`Start ${item.title}`}><Icon name="arrow" size={17} /></button></div>
            </article>
          ))}
        </div>
      </section>

      <section className="bottom-grid">
        <div className="panel learning-tip">
          <div className="tip-icon"><Icon name="spark" size={22} /></div>
          <div><span className="section-kicker">LEARNING TIP</span><h3>Understanding matters more than memorizing.</h3><p>After each explanation, apply the idea to a new situation. Transfer questions help check whether you can use the concept independently.</p></div>
        </div>
        <div className="panel support-panel">
          <div className="support-icon"><Icon name="message" size={22} /></div>
          <div><h3>Need a hand?</h3><p>Write your answer in your own words, even when you are not completely sure.</p><button className="text-button" onClick={onStart}>Start practicing <Icon name="arrow" size={17} /></button></div>
        </div>
      </section>
    </div>
  );
}
