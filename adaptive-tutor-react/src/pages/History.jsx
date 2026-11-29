import React, { useEffect, useState } from 'react';
import Icon from '../components/Icons.jsx';
import { getSessionHistory, getSessionDetails, DEMO_MODE } from '../services/api.js';

function formatStatus(value) {
  return String(value || 'unknown').replaceAll('_', ' ');
}

function displayValue(value) {
  if (value === null || value === undefined || value === '') return '';
  if (typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean') {
    return String(value);
  }
  return JSON.stringify(value, null, 2);
}

function firstValue(record, keys) {
  if (!record || typeof record !== 'object' || Array.isArray(record)) return '';
  for (const key of keys) {
    const value = record[key];
    if (value !== undefined && value !== null && value !== '') return value;
  }
  return '';
}

function ReportItems({ items, emptyMessage, kind = 'item' }) {
  if (!Array.isArray(items) || items.length === 0) {
    return <p>{emptyMessage}</p>;
  }

  return (
    <div className="feedback-detail-grid">
      {items.map((item, index) => {
        if (typeof item === 'string') {
          return (
            <div className="feedback-detail" key={`${kind}-${index}`}>
              <p>{item}</p>
            </div>
          );
        }

        const heading = firstValue(item, [
          'expected_key_point', 'key_point', 'description', 'label', 'short_name',
          'misconception_name', 'misconception_id', 'title', 'name', 'text',
        ]);
        const status = firstValue(item, [
          'coverage_status', 'status', 'semantic_validation',
          'validation_status', 'result',
        ]);
        const evidence = firstValue(item, [
          'evidence_quote', 'quote', 'supporting_evidence', 'evidence', 'excerpt',
        ]);
        const explanation = firstValue(item, [
          'reason', 'rationale', 'explanation', 'reasoning', 'feedback',
        ]);
        const importance = firstValue(item, ['importance', 'role']);

        return (
          <div className="feedback-detail" key={`${kind}-${index}`}>
            <strong>{displayValue(heading) || `${kind} ${index + 1}`}</strong>
            {importance && (
              <span className="muted-tag" style={{ marginLeft: '0.5rem' }}>
                {formatStatus(displayValue(importance))}
              </span>
            )}
            {status && <p><b>Status:</b> {formatStatus(displayValue(status))}</p>}
            {explanation && <p>{displayValue(explanation)}</p>}
            {evidence && <p><b>Evidence:</b> {displayValue(evidence)}</p>}
            {!heading && !status && !evidence && !explanation && (
              <pre style={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>
                {displayValue(item)}
              </pre>
            )}
          </div>
        );
      })}
    </div>
  );
}

function ReportPanel({ details }) {
  if (!details) return null;

  const session = details.session || {};
  const question = details.question || {};
  const prediction = details.prediction || {};
  const feedback = details.feedback || {};
  const gemini = details.gemini || {};
  const followUp = details.follow_up || {};
  const followUpAssessment = followUp.assessment || {};
  const adaptiveRecommendation = details.adaptive_recommendation || {};

  const correctness = prediction.correctness_label || gemini.correctness || 'Not available';
  const source = prediction.assessment_source || gemini.assessment_source || 'Not recorded';
  const formatCoverage = (value) => {
    if (value === undefined || value === null || value === '') return 'Not available';
    const number = Number(value);
    if (!Number.isFinite(number)) return 'Not available';
    return `${Math.round((number <= 1 ? number * 100 : number))}%`;
  };

  const rawCoverage = feedback.key_points_coverage ?? gemini.key_points_coverage;
  const rawRequiredCoverage =
    feedback.required_key_points_coverage ?? gemini.required_key_points_coverage;
  const rawSupportingCoverage =
    feedback.supporting_key_points_coverage ?? gemini.supporting_key_points_coverage;
  const rawAllCoverage =
    feedback.all_key_points_coverage ?? gemini.all_key_points_coverage;

  const hasSeparatedCoverage =
    rawRequiredCoverage !== undefined && rawRequiredCoverage !== null &&
    rawSupportingCoverage !== undefined && rawSupportingCoverage !== null &&
    rawAllCoverage !== undefined && rawAllCoverage !== null;

  const coverage = formatCoverage(rawCoverage);
  const requiredCoverage = formatCoverage(rawRequiredCoverage ?? rawCoverage);
  const supportingCoverage = formatCoverage(rawSupportingCoverage);
  const allCoverage = formatCoverage(rawAllCoverage ?? rawCoverage);

  const keyPoints = Array.isArray(feedback.key_points) && feedback.key_points.length
    ? feedback.key_points
    : (Array.isArray(gemini.key_points) ? gemini.key_points : []);

  const storedEvidence = Array.isArray(feedback.evidence) && feedback.evidence.length
    ? feedback.evidence
    : (Array.isArray(gemini.evidence) ? gemini.evidence : []);

  // Key-point evidence is stored with each key point. Use it when the
  // top-level evidence list is empty (common when no misconception exists).
  const keyPointEvidence = keyPoints
    .filter((point) => point && typeof point === 'object' && point.evidence_quote)
    .map((point) => ({
      expected_key_point: point.expected_key_point || point.key_point || 'Key point',
      evidence_quote: point.evidence_quote,
    }));

  const evidence = storedEvidence.length ? storedEvidence : keyPointEvidence;
  const misconceptions = Array.isArray(feedback.misconception_candidates) && feedback.misconception_candidates.length
    ? feedback.misconception_candidates
    : (Array.isArray(gemini.misconception_candidates) ? gemini.misconception_candidates : []);
  const diagnosisLabel = feedback.diagnosis?.label;
  const followUpExists = Boolean(followUp.question || followUp.answer || followUp.status !== 'not_requested');

  return (
    <section className="panel" style={{ marginTop: '1rem', padding: '1.25rem' }}>
      <div className="page-title-row">
        <div>
          <span className="section-kicker">SAVED AI ASSESSMENT REPORT</span>
          <h2 style={{ margin: '0.25rem 0' }}>{session.concept_id} · {session.question_id}</h2>
          <p>{question.question_text || 'Question text is not available.'}</p>
        </div>
        <span className="live-pill">Evaluated by {source === 'gemini' ? 'Gemini' : formatStatus(source)}</span>
      </div>

      {Object.keys(adaptiveRecommendation).length > 0 && (
        <section
          className="feedback-detail-grid assessment-report"
          aria-label="Saved Gemini adaptive recommendation"
          style={{ marginBottom: '1rem' }}
        >
          <div className="feedback-report-heading">
            <span className="section-kicker">GEMINI ADAPTIVE LEARNING DECISION</span>
            <span className="live-pill">Saved recommendation</span>
          </div>

          <div className="feedback-detail">
            <span className="section-kicker">NEXT LEARNING ACTION</span>
            <strong>
              {formatStatus(adaptiveRecommendation.learning_action)}
            </strong>
          </div>

          <div className="feedback-detail">
            <span className="section-kicker">TARGET SKILL</span>
            <strong>{adaptiveRecommendation.target_skill || 'Not recorded'}</strong>
          </div>

          <div className="feedback-detail">
            <span className="section-kicker">WHY GEMINI CHOSE THIS QUESTION</span>
            <p>{adaptiveRecommendation.rationale || 'Not recorded'}</p>
          </div>

          <div className="feedback-detail">
            <span className="section-kicker">LEARNING GUIDANCE</span>
            <p>
              {adaptiveRecommendation.intervention_guidance || 'Not recorded'}
            </p>
          </div>
        </section>
      )}

      <div className="feedback-detail-grid">
        <div className="feedback-detail">
          <span className="section-kicker">CORRECTNESS</span>
          <strong>{formatStatus(correctness)}</strong>
        </div>
        {hasSeparatedCoverage ? (
          <>
            <div className="feedback-detail">
              <span className="section-kicker">REQUIRED COVERAGE</span>
              <strong>{requiredCoverage}</strong>
            </div>
            <div className="feedback-detail">
              <span className="section-kicker">SUPPORTING COVERAGE</span>
              <strong>{supportingCoverage}</strong>
            </div>
            <div className="feedback-detail">
              <span className="section-kicker">ALL POINTS COVERAGE</span>
              <strong>{allCoverage}</strong>
            </div>
          </>
        ) : (
          <div className="feedback-detail">
            <span className="section-kicker">KEY POINTS COVERAGE</span>
            <strong>{coverage}</strong>
          </div>
        )}
        <div className="feedback-detail">
          <span className="section-kicker">MASTERY STATUS</span>
          <strong>{formatStatus(details.mastery_status || 'not_established')}</strong>
          <p>One response does not establish mastery.</p>
        </div>
        <div className="feedback-detail">
          <span className="section-kicker">REVIEW STATUS</span>
          <strong>{formatStatus(details.review_status || 'pending human SME review')}</strong>
        </div>
      </div>

      <div className="feedback-detail">
        <span className="section-kicker">YOUR ORIGINAL ANSWER</span>
        <p style={{ whiteSpace: 'pre-wrap' }}>{details.student_answer || 'No answer was saved for this session.'}</p>
      </div>

      {feedback.message && (
        <div className="feedback-detail">
          <span className="section-kicker">AI FEEDBACK</span>
          <p>{feedback.message}</p>
        </div>
      )}
      {diagnosisLabel && (
        <div className="feedback-detail feedback-diagnosis">
          <span className="section-kicker">REVIEW FOCUS</span>
          <strong>{diagnosisLabel}</strong>
          {feedback.diagnosis_note && <p>{feedback.diagnosis_note}</p>}
        </div>
      )}

      <h3 className="section-kicker" style={{ marginTop: '1.25rem' }}>KEY POINT ANALYSIS</h3>
      <ReportItems
        items={keyPoints}
        kind="Key point"
        emptyMessage="No key-point details were saved for this assessment."
      />

      <h3 className="section-kicker" style={{ marginTop: '1.25rem' }}>EVIDENCE FROM YOUR ANSWER</h3>
      <ReportItems
        items={evidence}
        kind="Evidence"
        emptyMessage="No evidence excerpts were saved for this assessment."
      />

      <h3 className="section-kicker" style={{ marginTop: '1.25rem' }}>MISCONCEPTION ANALYSIS</h3>
      {misconceptions.length > 0 ? (
        <ReportItems items={misconceptions} kind="Misconception" emptyMessage="" />
      ) : (
        <div className="feedback-detail">
          <p>No misconception candidate was returned by this assessment.</p>
          <p>Any misconception decision remains subject to human/SME review.</p>
        </div>
      )}

      {feedback.explanation && (
        <div className="feedback-detail">
          <span className="section-kicker">EXPLANATION</span>
          <p>{feedback.explanation}</p>
        </div>
      )}
      {feedback.hint && (
        <div className="feedback-detail">
          <span className="section-kicker">HINT</span>
          <p>{feedback.hint}</p>
        </div>
      )}

      {followUpExists && (
        <>
          <h3 className="section-kicker" style={{ marginTop: '1.5rem' }}>FOLLOW-UP ASSESSMENT</h3>
          <div className="feedback-detail-grid">
            <div className="feedback-detail">
              <span className="section-kicker">FOLLOW-UP STATUS</span>
              <strong>{formatStatus(followUp.status)}</strong>
            </div>
            <div className="feedback-detail">
              <span className="section-kicker">FOLLOW-UP EVALUATOR</span>
              <strong>
                {followUpAssessment.assessment_source === 'gemini' || followUpAssessment.status === 'completed'
                  ? 'Gemini'
                  : 'Not evaluated'}
              </strong>
            </div>
          </div>
          {followUp.question && (
            <div className="feedback-detail">
              <span className="section-kicker">FOLLOW-UP QUESTION</span>
              <p>{followUp.question}</p>
            </div>
          )}
          {followUp.answer && (
            <div className="feedback-detail">
              <span className="section-kicker">YOUR FOLLOW-UP ANSWER</span>
              <p style={{ whiteSpace: 'pre-wrap' }}>{followUp.answer}</p>
            </div>
          )}
          {Object.keys(followUpAssessment).length > 0 && (
            <div className="feedback-detail-grid">
              <div className="feedback-detail">
                <span className="section-kicker">FOLLOW-UP CORRECTNESS</span>
                <strong>{formatStatus(followUpAssessment.correctness || 'not available')}</strong>
              </div>
              <div className="feedback-detail">
                <span className="section-kicker">CHANGE IN UNDERSTANDING</span>
                <strong>{formatStatus(followUpAssessment.understanding_change || 'not available')}</strong>
              </div>
              {followUpAssessment.evidence_quote && (
                <div className="feedback-detail">
                  <span className="section-kicker">FOLLOW-UP EVIDENCE</span>
                  <p>{followUpAssessment.evidence_quote}</p>
                </div>
              )}
              {followUpAssessment.reasoning && (
                <div className="feedback-detail">
                  <span className="section-kicker">AI REASONING</span>
                  <p>{followUpAssessment.reasoning}</p>
                </div>
              )}
              {followUpAssessment.feedback && (
                <div className="feedback-detail">
                  <span className="section-kicker">NEXT LEARNING FEEDBACK</span>
                  <p>{followUpAssessment.feedback}</p>
                </div>
              )}
              <div className="feedback-detail">
                <span className="section-kicker">MISCONCEPTIONS RESOLVED</span>
                <p>{(followUpAssessment.resolved_misconception_ids || []).join(', ') || 'None reported'}</p>
                <span className="section-kicker">REMAINING</span>
                <p>{(followUpAssessment.remaining_misconception_ids || []).join(', ') || 'None reported'}</p>
              </div>
            </div>
          )}
        </>
      )}

      <div className="demo-notice" style={{ marginTop: '1rem' }}>
        <Icon name="info" size={18} />
        Saved report retrieved from the backend database. It was not re-evaluated.
      </div>
    </section>
  );
}

export default function History() {
  const [sessions, setSessions] = useState([]);
  const [error, setError] = useState('');
  const [selectedSessionId, setSelectedSessionId] = useState('');
  const [selectedDetails, setSelectedDetails] = useState(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState('');

  useEffect(() => {
    if (DEMO_MODE) return undefined;
    let active = true;
    getSessionHistory()
      .then((data) => {
        if (active) setSessions(data.sessions || []);
      })
      .catch((err) => {
        if (active) setError(err.message || 'Unable to load session history.');
      });
    return () => { active = false; };
  }, []);

  async function handleOpenSession(sessionId) {
    if (selectedSessionId === sessionId) {
      setSelectedSessionId('');
      setSelectedDetails(null);
      setDetailError('');
      return;
    }

    setSelectedSessionId(sessionId);
    setSelectedDetails(null);
    setDetailError('');
    setDetailLoading(true);
    try {
      const details = await getSessionDetails(sessionId);
      setSelectedDetails(details);
    } catch (err) {
      setDetailError(err.message || 'Unable to load the saved session report.');
    } finally {
      setDetailLoading(false);
    }
  }

  return (
    <div className="page-stack">
      <div className="page-title-row">
        <div>
          <span className="section-kicker">SESSION HISTORY</span>
          <h1>Your Learning History</h1>
          <p>Review your saved practice sessions and follow-up status.</p>
        </div>
        <span className="live-pill">{DEMO_MODE ? 'Demo mode' : 'Local API data'}</span>
      </div>

      {error && <div className="error-banner">{error}</div>}

      {sessions.length === 0 ? (
        <div className="empty-history panel">
          <div className="empty-illustration"><Icon name="clock" size={42} /></div>
          <h2>No saved sessions yet</h2>
          <p>Start a learning session to build a history of your questions, answers, and feedback.</p>
        </div>
      ) : (
        <div className="history-list">
          {sessions.map((item) => {
            const selected = selectedSessionId === item.session_id;
            return (
              <article className="panel history-row" key={item.session_id} style={{ display: 'block' }}>
                <button
                  type="button"
                  onClick={() => handleOpenSession(item.session_id)}
                  aria-expanded={selected}
                  className="history-row-trigger"
                  style={{
                    width: '100%',
                    display: 'flex',
                    alignItems: 'center',
                    gap: '1rem',
                    padding: 0,
                    border: 0,
                    background: 'transparent',
                    color: 'inherit',
                    textAlign: 'left',
                    font: 'inherit',
                    cursor: 'pointer',
                  }}
                >
                  <div className="history-icon"><Icon name="bookOpen" /></div>
                  <div className="history-info" style={{ flex: 1 }}>
                    <strong>{item.concept_id} · {item.question_id}</strong>
                    <span>{new Date(item.created_at).toLocaleString()}</span>
                  </div>
                  <div className="history-status">
                    <span>{formatStatus(item.status)}</span>
                    <small>Follow-up: {formatStatus(item.follow_up_status)}</small>
                    <small>{selected ? 'Hide saved report' : 'View saved report'}</small>
                  </div>
                </button>

                {selected && (
                  <div style={{ marginTop: '1rem' }}>
                    {detailLoading && <div className="demo-notice">Loading saved report…</div>}
                    {detailError && <div className="error-banner">{detailError}</div>}
                    {selectedDetails && <ReportPanel details={selectedDetails} />}
                  </div>
                )}
              </article>
            );
          })}
        </div>
      )}
    </div>
  );
}
