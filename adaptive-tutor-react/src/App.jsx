import React, { useState } from 'react';
import Icon from './components/Icons.jsx';
import Dashboard from './pages/Dashboard.jsx';
import Learning from './pages/Learning.jsx';
import Session from './pages/Session.jsx';
import Progress from './pages/Progress.jsx';
import History from './pages/History.jsx';
import Settings from './pages/Settings.jsx';
import { DEMO_MODE } from './services/api.js';

const navItems = [
  { id: 'home', label: 'Overview', icon: 'home', group: 'main' },
  { id: 'learning', label: 'Learning paths', icon: 'book', group: 'main' },
  { id: 'session', label: 'New learning session', icon: 'play', group: 'main', accent: true },
  { id: 'progress', label: 'My progress', icon: 'chart', group: 'activity' },
  { id: 'history', label: 'Session history', icon: 'clock', group: 'activity' },
  { id: 'settings', label: 'Settings', icon: 'settings', group: 'other' },
];

const pageTitles = {
  home: 'Overview',
  learning: 'Learning paths',
  session: 'Learning session',
  progress: 'My progress',
  history: 'Session history',
  settings: 'Settings',
};

export default function App() {
  const [activePage, setActivePage] = useState('home');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [preferredConceptId, setPreferredConceptId] = useState('GD_01');

  function navigate(page, conceptId) {
    if (conceptId) setPreferredConceptId(conceptId);
    setActivePage(page);
    setMobileMenuOpen(false);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  function startSession(conceptId) {
    navigate('session', conceptId || preferredConceptId);
  }

  function renderPage() {
    switch (activePage) {
      case 'learning': return <Learning onStart={startSession} />;
      case 'session': return <Session initialConceptId={preferredConceptId} />;
      case 'progress': return <Progress />;
      case 'history': return <History />;
      case 'settings': return <Settings />;
      default: return <Dashboard onStart={() => startSession()} onNavigate={navigate} />;
    }
  }

  return (
    <div className="app-shell theme-light redesigned-app" dir="ltr">
      {mobileMenuOpen && (
        <button
          className="mobile-scrim"
          aria-label="Close navigation"
          onClick={() => setMobileMenuOpen(false)}
        />
      )}

      <aside className={`sidebar redesigned-sidebar ${mobileMenuOpen ? 'sidebar-open' : ''}`}>
        <div className="brand-lockup redesigned-brand">
          <div className="brand-symbol"><Icon name="leaf" size={25} /></div>
          <div className="brand-copy">
            <strong>Adaptive Tutor</strong>
            <span>Intelligent learning platform</span>
          </div>
          <button className="mobile-close" onClick={() => setMobileMenuOpen(false)} aria-label="Close navigation">
            <Icon name="close" />
          </button>
        </div>

        <div className="sidebar-profile redesigned-profile">
          <div className="profile-avatar">S</div>
          <div className="profile-copy">
            <strong>Student workspace</strong>
            <span>Personal learning space</span>
          </div>
          <span className="profile-dot" title="Workspace active" />
        </div>

        <nav className="sidebar-nav redesigned-nav" aria-label="Main navigation">
          <span className="nav-caption">WORKSPACE</span>
          {navItems.filter((item) => item.group === 'main').map((item) => (
            <button
              key={item.id}
              className={`nav-link ${activePage === item.id ? 'active' : ''} ${item.accent ? 'nav-cta' : ''}`}
              onClick={() => item.id === 'session' ? startSession() : navigate(item.id)}
            >
              <Icon name={item.icon} size={19} />
              <span>{item.label}</span>
              {item.accent && <span className="nav-plus">+</span>}
            </button>
          ))}

          <span className="nav-caption nav-caption-spaced">YOUR ACTIVITY</span>
          {navItems.filter((item) => item.group === 'activity').map((item) => (
            <button
              key={item.id}
              className={`nav-link ${activePage === item.id ? 'active' : ''}`}
              onClick={() => navigate(item.id)}
            >
              <Icon name={item.icon} size={19} />
              <span>{item.label}</span>
            </button>
          ))}

          <span className="nav-caption nav-caption-spaced">PREFERENCES</span>
          {navItems.filter((item) => item.group === 'other').map((item) => (
            <button
              key={item.id}
              className={`nav-link ${activePage === item.id ? 'active' : ''}`}
              onClick={() => navigate(item.id)}
            >
              <Icon name={item.icon} size={19} />
              <span>{item.label}</span>
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="sidebar-help redesigned-help">
            <div className="help-icon"><Icon name="spark" size={19} /></div>
            <strong>Keep moving forward</strong>
            <p>Build understanding one question at a time. Every attempt is a step forward.</p>
            <button onClick={() => startSession()}>
              Start practicing <Icon name="arrow" size={15} />
            </button>
          </div>
          <div className="sidebar-version">
            <span className="version-dot" />
            Adaptive Tutor AI
            <span>v0.1</span>
          </div>
        </div>
      </aside>

      <main className="main-area redesigned-main">
        <header className="topbar redesigned-topbar">
          <div className="topbar-right">
            <button
              className="mobile-menu-button"
              aria-label="Open navigation"
              onClick={() => setMobileMenuOpen(true)}
            >
              <Icon name="menu" />
            </button>
            <div className="breadcrumb">
              <span>Adaptive Tutor</span>
              <Icon name="chevron" size={14} />
              <strong>{pageTitles[activePage]}</strong>
            </div>
          </div>

          <div className="topbar-left">
            <span className={DEMO_MODE ? 'connection-pill demo' : 'connection-pill live'}>
              <i />
              {DEMO_MODE ? 'Demo environment' : 'API environment'}
            </span>
            <button
              className="icon-button"
              title="Help and settings"
              aria-label="Help and settings"
              onClick={() => navigate('settings')}
            >
              <Icon name="help" size={19} />
            </button>
            <div className="top-avatar">S</div>
          </div>
        </header>

        <div className="content-wrap redesigned-content">
          <div className="page-context">
            <span className="context-dot" />
            <span>YOUR PERSONAL AI LEARNING SPACE</span>
          </div>
          {renderPage()}
          <footer className="page-footer redesigned-footer">
            <span>© 2026 Adaptive Tutor AI</span>
            <span>Learn with understanding, not memorization <span className="footer-leaf">✦</span></span>
          </footer>
        </div>
      </main>
    </div>
  );
}
