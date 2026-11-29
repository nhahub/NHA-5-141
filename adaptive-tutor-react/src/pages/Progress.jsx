import React, { useEffect, useState } from 'react';
import Icon from '../components/Icons.jsx';
import { getLearningProgress, DEMO_MODE } from '../services/api.js';
import { CONCEPTS } from '../data/questionBank.js';

export default function Progress() {
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  useEffect(() => {
    if (DEMO_MODE) return;
    getLearningProgress().then(setData).catch((err) => setError(err.message || 'Unable to load progress.'));
  }, []);

  const conceptStats = new Map((data?.concepts || []).map((item) => [item.concept_id, item]));
  const totalSessions = (data?.concepts || []).reduce((sum, item) => sum + Number(item.sessions || 0), 0);
  const totalEvaluated = (data?.concepts || []).reduce((sum, item) => sum + Number(item.evaluated || 0), 0);

  return (
    <div className="page-stack">
      <div className="page-title-row"><div><span className="section-kicker">LEARNING ANALYTICS</span><h1>My Progress</h1><p>Your recorded practice activity across the learning concepts.</p></div><span className="live-pill">{DEMO_MODE ? 'Demo data' : 'Local API data'}</span></div>
      {error && <div className="error-banner">{error}</div>}
      <div className="progress-empty panel">
        <div className="empty-illustration"><Icon name="chart" size={44} /></div>
        <h2>{totalSessions ? 'Your learning activity' : 'Your learning journey starts here'}</h2>
        <p>These numbers describe recorded activity only. The prototype does not infer mastery from a single answer or from session counts.</p>
        <div className="progress-empty-stats"><div><strong>{DEMO_MODE ? '—' : totalSessions}</strong><span>Sessions created</span></div><div><strong>Not established</strong><span>Mastery status</span></div><div><strong>{DEMO_MODE ? '—' : totalEvaluated}</strong><span>Answers evaluated</span></div></div>
      </div>
      <section className="section-block"><div className="section-heading"><div><span className="section-kicker">CONCEPT ACTIVITY</span><h2>Learning concepts</h2><p>Session counts are updated by the Python backend.</p></div></div>
        <div className="progress-concepts">{CONCEPTS.map((item) => { const stat = conceptStats.get(item.id); return <div className="progress-concept" key={item.id}><div className="progress-concept-icon"><Icon name="book" /></div><div className="progress-concept-info"><strong>{item.title}</strong><span>{item.id} · {stat ? `${stat.sessions} sessions · ${stat.evaluated} evaluated` : `${item.questionCount} demo questions`}</span></div><span className="muted-tag">{stat ? 'Activity recorded' : 'Not started'}</span></div>; })}</div>
      </section>
    </div>
  );
}
