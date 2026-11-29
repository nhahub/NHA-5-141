import React, { useEffect, useState } from 'react';
import Icon from '../components/Icons.jsx';
import { API_BASE_URL, checkApiHealth, DEMO_MODE } from '../services/api.js';

export default function Settings() {
  const [health, setHealth] = useState({ loading: true, status: 'unknown' });
  useEffect(() => {
    let mounted = true;
    checkApiHealth().then((data) => { if (mounted) setHealth({ loading: false, status: data.status, message: data.message }); })
      .catch((error) => { if (mounted) setHealth({ loading: false, status: 'offline', message: error.message }); });
    return () => { mounted = false; };
  }, []);

  const components = [
    ['Correctness Classifier', 'Integrated in the Python pipeline'],
    ['Diagnosis Eligibility Gate', 'Integrated in the Python pipeline'],
    ['Misconception Open-Set Classifier', 'Integrated in the Python pipeline'],
    ['Adaptive Feedback Engine', 'Integrated in the Python pipeline'],
    ['Learning Session Manager', DEMO_MODE ? 'Demo session flow' : 'Connected to local API'],
    ['Question Bank', DEMO_MODE ? 'Local rotating demo bank' : 'Questions issued by the backend'],
  ];

  return (
    <div className="page-stack">
      <div className="page-title-row"><div><span className="section-kicker">APPLICATION SETTINGS</span><h1>Settings & Connectivity</h1><p>Runtime configuration and connection status for the learning platform.</p></div></div>
      <section className="panel settings-card">
        <div className="settings-title"><div className="settings-icon"><Icon name="shield" /></div><div><h2>Backend Status</h2><p>The React app communicates with the Python models through a REST API.</p></div></div>
        <div className="settings-row"><span>Runtime mode</span><strong>{DEMO_MODE ? 'Demo Mode' : 'API Mode'}</strong></div>
        <div className="settings-row"><span>API base URL</span><code dir="ltr">{API_BASE_URL}</code></div>
        <div className="settings-row"><span>Connection</span><strong className={health.status === 'offline' ? 'status-offline' : 'status-online'}>{health.loading ? 'Checking…' : health.status === 'ok' ? 'Connected' : health.status === 'demo' ? 'Local demo' : 'Offline'}</strong></div>
        {health.message && <div className="settings-message">{health.message}</div>}
      </section>
      <section className="panel settings-card">
        <div className="settings-title"><div className="settings-icon"><Icon name="book" /></div><div><h2>System Components</h2><p>Current prototype components and integration status.</p></div></div>
        {components.map(([name, status]) => <div className="settings-row" key={name}><span>{name}</span><span className="muted-tag">{status}</span></div>)}
      </section>
      <div className="info-note"><Icon name="info" size={18} /><p>Joblib models are never loaded in the browser. Model inference stays in the Python backend; the React app sends requests through the API.</p></div>
    </div>
  );
}
