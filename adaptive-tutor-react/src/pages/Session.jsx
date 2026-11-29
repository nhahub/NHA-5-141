import React, { useMemo, useState } from 'react';
import Icon from '../components/Icons.jsx';
import { createLearningSession, submitStudentAnswer, submitFollowUpAnswer, DEMO_MODE } from '../services/api.js';
import { CONCEPTS, getNextDemoQuestion, getQuestionPoolSize } from '../data/questionBank.js';

function firstText(...values) {
  for (const value of values) {
    if (typeof value === 'string' && value.trim()) return value.trim();
    if (typeof value === 'number' || typeof value === 'boolean') return String(value);
  }
  return '';
}

function assessmentSourceLabel(payload) {
  const raw = firstText(
    payload?.prediction?.assessment_source,
    payload?.gemini?.assessment_source,
    payload?.assessment_source,
    payload?.assessment_method,
    payload?.prediction?.pipeline_status,
    payload?.pipeline_status,
  ).toLowerCase();

  if (raw.includes('gemini')) return 'Evaluated by Gemini';
  if (raw.includes('deepseek')) return 'Evaluated by DeepSeek';
  if (raw.includes('local_ml') || raw.includes('local-ml') || raw.includes('local model')) {
    return 'Evaluated by Local ML';
  }
  return 'Evaluation completed — source not reported';
}

function asList(value) {
  return Array.isArray(value) ? value : [];
}

function keyPointTitle(item, index) {
  if (typeof item === 'string') return item;
  return firstText(
    item?.expected_key_point,
    item?.key_point,
    item?.point,
    item?.label,
    item?.title,
    item?.name,
    item?.description,
    item?.text,
  ) || `Key point ${index + 1}`;
}

function keyPointStatus(item) {
  const explicit = firstText(
    item?.coverage_status,
    item?.support_status,
    item?.status,
    item?.result,
  );
  if (explicit) return explicit.replaceAll('_', ' ');

  const supported = item?.covered ?? item?.is_covered ?? item?.supported ?? item?.is_supported;
  if (supported === true) return 'covered';
  if (supported === false) return 'not covered';
  return '';
}

function evidenceDetails(item) {
  if (typeof item === 'string') return { quote: item, detail: '', source: '' };
  return {
    quote: firstText(item?.evidence_quote, item?.exact_quote, item?.quote, item?.student_quote, item?.text),
    detail: firstText(item?.rationale, item?.reason, item?.explanation, item?.description, item?.validation_reason),
    source: firstText(item?.misconception_id, item?.key_point_id, item?.evidence_type, item?.type),
  };
}

function candidateDetails(item, index) {
  if (typeof item === 'string') {
    return { label: item, status: '', quote: '', reason: '' };
  }
  return {
    label: firstText(item?.misconception_id, item?.label, item?.short_name, item?.name) || `Candidate ${index + 1}`,
    status: firstText(item?.semantic_validation, item?.validation_status, item?.status, item?.decision),
    quote: firstText(item?.evidence_quote, item?.quote, item?.evidence?.quote),
    reason: firstText(item?.reason, item?.rationale, item?.explanation, item?.validation_reason),
  };
}

function displayIds(value) {
  const ids = asList(value).filter((item) => typeof item === 'string' && item.trim());
  return ids.length ? ids.join(', ') : 'None reported';
}

export default function Session({ initialConceptId = 'GD_01' }) {
  const [conceptId, setConceptId] = useState(initialConceptId);
  const [previewQuestion, setPreviewQuestion] = useState(() => getNextDemoQuestion(initialConceptId));
  const [previewedQuestionIds, setPreviewedQuestionIds] = useState([previewQuestion.id]);
  const [session, setSession] = useState(null);
  const [answer, setAnswer] = useState('');
  const [result, setResult] = useState(null);
  const [followUpAnswer, setFollowUpAnswer] = useState('');
  const [followUpResult, setFollowUpResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  const activeConcept = useMemo(() => CONCEPTS.find((concept) => concept.id === conceptId) || CONCEPTS[0], [conceptId]);
  const poolSize = getQuestionPoolSize(conceptId);

  const reportPrediction = result?.prediction || {};
  const reportGemini = result?.gemini || {};
  const reportFeedback = result?.feedback || {};
  const correctnessLabel = firstText(
    reportPrediction.correctness_label,
    reportGemini.correctness,
    result?.correctness_label,
  );
  const rawCoverage = reportFeedback.key_points_coverage ?? reportGemini.key_points_coverage;

  const formatCoverage = (value) => {
    if (value === undefined || value === null || value === '') return '';
    const number = Number(value);
    if (!Number.isFinite(number)) return '';
    return `${Math.round((number <= 1 ? number : number / 100) * 100)}%`;
  };

  const coverageLabel = formatCoverage(rawCoverage);

  const rawRequiredCoverage =
    reportFeedback.required_key_points_coverage ??
    reportGemini.required_key_points_coverage;

  const rawSupportingCoverage =
    reportFeedback.supporting_key_points_coverage ??
    reportGemini.supporting_key_points_coverage;

  const rawAllCoverage =
    reportFeedback.all_key_points_coverage ??
    reportGemini.all_key_points_coverage;

  const hasSeparatedCoverage =
    rawRequiredCoverage !== undefined && rawRequiredCoverage !== null;

  const requiredCoverageLabel = formatCoverage(rawRequiredCoverage);
  const supportingCoverageLabel = formatCoverage(rawSupportingCoverage);
  const allCoverageLabel = formatCoverage(rawAllCoverage ?? rawCoverage);

  const keyPoints = asList(reportFeedback.key_points ?? reportGemini.key_points);
  const evidenceItems = asList(reportFeedback.evidence ?? reportGemini.evidence);
  const misconceptionCandidates = asList(
    reportFeedback.misconception_candidates ?? reportGemini.misconception_candidates,
  );
  const diagnosisNote = firstText(
    reportFeedback.diagnosis_note,
    result?.review_status,
    reportGemini.review_status,
  );

  function chooseConcept(nextConceptId) {
    setConceptId(nextConceptId);
    const next = getNextDemoQuestion(nextConceptId, []);
    setPreviewQuestion(next);
    setPreviewedQuestionIds([next.id]);
    setError('');
  }

  function handleAnotherQuestion() {
    const next = getNextDemoQuestion(conceptId, previewedQuestionIds);
    setPreviewQuestion(next);
    setPreviewedQuestionIds((current) => [...current, next.id]);
  }

  async function handleStart(event) {
    event.preventDefault();
    setBusy(true);
    setError('');
    setResult(null);
    setFollowUpAnswer('');
    setFollowUpResult(null);
    setAnswer('');
    try {
      const created = await createLearningSession({ conceptId, question: previewQuestion });
      const returnedQuestion = created.question_text || created.question?.prompt;
      if (!returnedQuestion || (!DEMO_MODE && !created.question_id)) {
        throw new Error('The backend must return a fresh question_text and question_id from POST /sessions.');
      }
      setSession({
        ...created,
        question_id: created.question_id || previewQuestion.id,
        question_text: returnedQuestion,
        question_difficulty: created.difficulty || (DEMO_MODE ? previewQuestion.difficulty : 'Backend selected'),
        question_skill: created.skill || (DEMO_MODE ? previewQuestion.skill : 'Dynamic question'),
        concept_label: activeConcept.title,
      });
    } catch (err) {
      setError(err.message || 'Unable to start the session. Check the backend connection.');
    } finally {
      setBusy(false);
    }
  }

  async function handleSubmit(event) {
    event.preventDefault();
    if (!answer.trim()) return;
    setBusy(true);
    setError('');
    try {
      const evaluated = await submitStudentAnswer(session.session_id, answer.trim());
      setResult(evaluated);
    } catch (err) {
      setError(err.message || 'Unable to submit your answer.');
    } finally {
      setBusy(false);
    }
  }

  async function handleFollowUpSubmit(event) {
    event.preventDefault();
    if (!followUpAnswer.trim()) return;
    setBusy(true);
    setError('');
    try {
      const saved = await submitFollowUpAnswer(session.session_id, followUpAnswer.trim());
      setFollowUpResult(saved);
    } catch (err) {
      setError(err.message || 'Unable to save the follow-up response.');
    } finally {
      setBusy(false);
    }
  }

  function resetSession() {
    setSession(null);
    setResult(null);
    setFollowUpAnswer('');
    setFollowUpResult(null);
    setAnswer('');
    setError('');
    const next = getNextDemoQuestion(conceptId, [session?.question_id]);
    setPreviewQuestion(next);
    setPreviewedQuestionIds([next.id]);
  }

  return (
    <div className="page-stack session-page">
      <div className="page-title-row"><div><span className="section-kicker">PRACTICE WORKSPACE</span><h1>Start a Learning Session</h1><p>Choose a concept, explore a changing question, and explain your thinking in your own words.</p></div><span className={DEMO_MODE ? 'demo-pill' : 'live-pill'}>{DEMO_MODE ? 'Demo Mode' : 'API Mode'}</span></div>

      {!session ? (
        <form className="panel session-start-card" onSubmit={handleStart}>
          <div className="step-heading"><div className="step-badge">01</div><div><h2>Choose a concept</h2><p>Each concept has a rotating question bank. Questions are not fixed to one prompt.</p></div></div>
          <label className="field-label" htmlFor="concept-select">Learning concept</label>
          <select id="concept-select" className="select-control" value={conceptId} onChange={(event) => chooseConcept(event.target.value)}>
            {CONCEPTS.map((concept) => <option key={concept.id} value={concept.id}>{concept.title}</option>)}
          </select>
          <div className="question-preview">
            <div className="preview-heading"><span className="preview-icon"><Icon name="bookOpen" /></span><div><span className="section-kicker">{DEMO_MODE ? 'YOUR NEXT PRACTICE QUESTION' : 'SERVER-SELECTED QUESTION'}</span><h3>{DEMO_MODE ? 'Think it through' : 'A fresh question is ready'}</h3></div></div>
            {DEMO_MODE ? (
              <>
                <div className="question-detail-row"><span className="concept-id">{previewQuestion.id}</span><span className="muted-tag">{previewQuestion.difficulty}</span><span className="muted-tag">{previewQuestion.skill}</span></div>
                <p className="dynamic-question-text">{previewQuestion.prompt}</p>
                <div className="question-preview-actions"><span>{poolSize} demo questions available</span><button type="button" className="button button-outline" onClick={handleAnotherQuestion}><Icon name="shuffle" size={16} /> Get another preview</button></div>
              </>
            ) : (
              <p className="dynamic-question-text">When you start, the Python backend will select an unused question from the current project question bank for this concept. Held-out test questions are excluded when the dataset marks them as such.</p>
            )}
            <div className="question-meta"><span><Icon name="clock" size={15} /> 5–8 minutes</span><span><Icon name="message" size={15} /> Written response</span><span><Icon name="shuffle" size={15} /> {DEMO_MODE ? 'Local rotating bank' : 'Project question bank'}</span></div>
          </div>
          {DEMO_MODE ? <div className="demo-notice"><Icon name="info" size={18} /> Demo mode is enabled. Questions rotate locally without repeating until the concept's question bank is exhausted. AI assessment will not run until the backend is connected.</div> : <div className="demo-notice"><Icon name="info" size={18} /> The preview is illustrative. When you start, the backend must issue a fresh question from the project dataset.</div>}
          {error && <div className="error-banner">{error}</div>}
          <button className="button button-primary button-wide" type="submit" disabled={busy}>{busy ? 'Creating session…' : DEMO_MODE ? 'Start this question' : 'Start session (server selects a question)'} <Icon name="arrow" size={18} /></button>
        </form>
      ) : (
        <div className="session-workspace">
          <div className="session-progress-line"><span>Current session</span><span className="session-id">{session.session_id}</span></div>
          <section className="panel current-question-card">
            <div className="question-topline"><span className="concept-id">{session.concept_id} · {session.question_id}</span><span className="session-state"><span className="level-dot" /> Open question · {session.question_difficulty}</span></div>
            <h2>{session.concept_label}</h2>
            <div className="question-text" dir="ltr">{session.question_text}</div>

            {session.adaptive_recommendation && (
              <section
                className="feedback-detail-grid assessment-report"
                aria-label="Gemini adaptive learning recommendation"
                style={{ marginTop: '1rem' }}
              >
                <div className="feedback-report-heading">
                  <span className="section-kicker">GEMINI ADAPTIVE LEARNING PLAN</span>
                  <span className="live-pill">Selected by Gemini</span>
                </div>

                <div className="feedback-detail">
                  <span className="section-kicker">NEXT LEARNING ACTION</span>
                  <strong>
                    {String(
                      session.adaptive_recommendation.learning_action || 'Practice',
                    ).replaceAll('_', ' ')}
                  </strong>
                </div>

                <div className="feedback-detail">
                  <span className="section-kicker">TARGET SKILL</span>
                  <strong>
                    {session.adaptive_recommendation.target_skill || session.question_skill}
                  </strong>
                </div>

                <div className="feedback-detail">
                  <span className="section-kicker">WHY THIS QUESTION?</span>
                  <p>{session.adaptive_recommendation.rationale}</p>
                </div>

                <div className="feedback-detail">
                  <span className="section-kicker">LEARNING GUIDANCE</span>
                  <p>{session.adaptive_recommendation.intervention_guidance}</p>
                </div>
              </section>
            )}

            {!result ? (
              <form onSubmit={handleSubmit}>
                <label className="field-label" htmlFor="student-answer">Your answer</label>
                <textarea id="student-answer" className="answer-input" rows="7" value={answer} onChange={(event) => setAnswer(event.target.value)} placeholder="Explain your reasoning, show your steps, or give an example…" required minLength={5} />
                <div className="answer-footer"><span>{answer.trim().length} characters</span><button className="button button-primary" type="submit" disabled={busy || answer.trim().length < 5}>{busy ? 'Submitting…' : 'Submit answer'} <Icon name="send" size={17} /></button></div>
              </form>
            ) : (
              <div className="answer-result-stack">
                <div className={`result-demo-card ${result.evaluated ? 'result-live' : ''}`}>
                  <div className="result-icon"><Icon name={result.evaluated ? 'spark' : 'check'} size={22} /></div>
                  <div>
                    <h3>{result.feedback?.title || 'Answer received'}</h3>
                    <p>{result.feedback?.message || result.message || 'Your answer was received.'}</p>
                    <span className={result.evaluated ? 'live-pill' : 'demo-pill'}>{result.evaluated ? assessmentSourceLabel(result) : 'Demo response — not evaluated'}</span>
                  </div>
                </div>
                {result.feedback && (
                  <div className="feedback-detail-grid">
                    {result.feedback.diagnosis?.label && <div className="feedback-detail feedback-diagnosis"><span className="section-kicker">REVIEW FOCUS</span><strong>{result.feedback.diagnosis.label}</strong></div>}
                    {result.feedback.intervention_type && <div className="feedback-detail"><span className="section-kicker">LEARNING ACTIVITY</span><strong>{result.feedback.intervention_type.replaceAll('_', ' ')}</strong></div>}
                    {result.feedback.hint && <div className="feedback-detail"><span className="section-kicker">HINT</span><p>{result.feedback.hint}</p></div>}
                    {result.feedback.explanation && <div className="feedback-detail"><span className="section-kicker">EXPLANATION</span><p>{result.feedback.explanation}</p></div>}
                  </div>
                )}
                {result.evaluated && (
                  <section className="feedback-detail-grid assessment-report" aria-label="AI assessment report">
                    <div className="feedback-report-heading">
                      <span className="section-kicker">AI ASSESSMENT REPORT</span>
                    </div>
                    {correctnessLabel && (
                      <div className="feedback-detail">
                        <span className="section-kicker">CORRECTNESS</span>
                        <strong>{correctnessLabel.replaceAll('_', ' ')}</strong>
                      </div>
                    )}
                    {hasSeparatedCoverage ? (
                      <>
                        <div className="feedback-detail">
                          <span className="section-kicker">REQUIRED COVERAGE</span>
                          <strong>{requiredCoverageLabel || 'Not available'}</strong>
                        </div>
                        <div className="feedback-detail">
                          <span className="section-kicker">SUPPORTING COVERAGE</span>
                          <strong>{supportingCoverageLabel || 'Not available'}</strong>
                        </div>
                        <div className="feedback-detail">
                          <span className="section-kicker">ALL POINTS COVERAGE</span>
                          <strong>{allCoverageLabel || 'Not available'}</strong>
                        </div>
                      </>
                    ) : coverageLabel ? (
                      <div className="feedback-detail">
                        <span className="section-kicker">KEY POINTS COVERAGE</span>
                        <strong>{coverageLabel}</strong>
                      </div>
                    ) : null}
                    {keyPoints.length > 0 && (
                      <div className="feedback-detail">
                        <span className="section-kicker">KEY POINT ANALYSIS</span>
                        <ul>
                          {keyPoints.map((item, index) => {
                            const status = keyPointStatus(item);
                            const quote = evidenceDetails(item).quote;
                            return (
                              <li key={`key-point-${index}`}>
                                <strong>{keyPointTitle(item, index)}</strong>
                                {item.importance && (
                                  <span className="muted-tag">
                                    {String(item.importance).toUpperCase()}
                                  </span>
                                )}
                                {status && <span> — {status}</span>}
                                {quote && <p>Evidence: “{quote}”</p>}
                              </li>
                            );
                          })}
                        </ul>
                      </div>
                    )}
                    {evidenceItems.length > 0 && (
                      <div className="feedback-detail">
                        <span className="section-kicker">EVIDENCE FROM YOUR ANSWER</span>
                        {evidenceItems.map((item, index) => {
                          const evidence = evidenceDetails(item);
                          return (
                            <div key={`evidence-${index}`}>
                              {evidence.source && <strong>{evidence.source.replaceAll('_', ' ')}</strong>}
                              {evidence.quote && <p>“{evidence.quote}”</p>}
                              {evidence.detail && <p>{evidence.detail}</p>}
                            </div>
                          );
                        })}
                      </div>
                    )}
                    <div className="feedback-detail">
                        <span className="section-kicker">MISCONCEPTION ANALYSIS</span>
                        {reportFeedback.diagnosis?.label && (
                          <p><strong>{reportFeedback.diagnosis.label}</strong></p>
                        )}
                        {misconceptionCandidates.length > 0 ? (
                          <ul>
                            {misconceptionCandidates.map((item, index) => {
                              const candidate = candidateDetails(item, index);
                              return (
                                <li key={`misconception-${index}`}>
                                  <strong>{candidate.label}</strong>
                                  {candidate.status && <span> — {candidate.status.replaceAll('_', ' ')}</span>}
                                  {candidate.quote && <p>Evidence: “{candidate.quote}”</p>}
                                  {candidate.reason && <p>{candidate.reason}</p>}
                                </li>
                              );
                            })}
                          </ul>
                        ) : (
                          <p>No misconception candidate was returned by this assessment.</p>
                        )}
                        {(diagnosisNote || result.review_status === 'pending_human_sme_review') && (
                          <p>{diagnosisNote || 'Any misconception candidate remains pending human/SME review.'}</p>
                        )}
                    </div>
                    <div className="feedback-detail">
                      <span className="section-kicker">MASTERY STATUS</span>
                      <strong>{firstText(result.mastery_status, reportGemini.mastery_status) || 'not established'}</strong>
                      <p>One answer does not establish mastery.</p>
                    </div>
                  </section>
                )}
                {result.feedback?.intervention_validation_status === 'ai_revised_pending_instructor_review' && (
                  <div className="demo-notice"><Icon name="info" size={18} />Prototype intervention content — instructor review is still pending.</div>
                )}
                {result.feedback?.follow_up_question && !followUpResult && (
                  <form className="follow-up-card" onSubmit={handleFollowUpSubmit}>
                    <span className="section-kicker">YOUR NEXT STEP</span>
                    <h3>{result.feedback.follow_up_question}</h3>
                    <label className="field-label" htmlFor="follow-up-answer">Your follow-up response</label>
                    <textarea id="follow-up-answer" className="answer-input" rows="5" value={followUpAnswer} onChange={(event) => setFollowUpAnswer(event.target.value)} placeholder="Explain your reasoning in your own words…" required minLength={2} />
                    <div className="answer-footer"><span>{followUpAnswer.trim().length} characters</span><button className="button button-primary" type="submit" disabled={busy || followUpAnswer.trim().length < 2}>{busy ? 'Saving…' : 'Submit follow-up'} <Icon name="send" size={16} /></button></div>
                  </form>
                )}
                {followUpResult && (
                  <div className="follow-up-card">
                    <span className="section-kicker">FOLLOW-UP ASSESSMENT</span>
                    <h3>
                      {followUpResult.status === 'completed_surface_only'
                        ? 'Surface-level comparison complete'
                        : 'Follow-up response received'}
                    </h3>
                    <p>{followUpResult.message}</p>

                    {followUpResult.assessment?.status === 'completed' && (
                      <div className="feedback-detail-grid">
                        <div className="feedback-detail">
                          <span className="section-kicker">FOLLOW-UP EVALUATOR</span>
                          <strong>{assessmentSourceLabel({
                            assessment_source: followUpResult.assessment.assessment_source,
                            assessment_method: followUpResult.assessment_method,
                          })}</strong>
                        </div>
                        <div className="feedback-detail">
                          <span className="section-kicker">FOLLOW-UP CORRECTNESS</span>
                          <strong>{firstText(followUpResult.assessment.correctness).replaceAll('_', ' ') || 'Not reported'}</strong>
                        </div>
                        <div className="feedback-detail">
                          <span className="section-kicker">CHANGE IN UNDERSTANDING</span>
                          <strong>{firstText(followUpResult.assessment.understanding_change).replaceAll('_', ' ') || 'Not reported'}</strong>
                        </div>
                        {followUpResult.assessment.evidence_quote && (
                          <div className="feedback-detail">
                            <span className="section-kicker">FOLLOW-UP EVIDENCE</span>
                            <p>“{followUpResult.assessment.evidence_quote}”</p>
                          </div>
                        )}
                        {followUpResult.assessment.reasoning && (
                          <div className="feedback-detail">
                            <span className="section-kicker">AI REASONING</span>
                            <p>{followUpResult.assessment.reasoning}</p>
                          </div>
                        )}
                        {followUpResult.assessment.feedback && (
                          <div className="feedback-detail">
                            <span className="section-kicker">NEXT LEARNING FEEDBACK</span>
                            <p>{followUpResult.assessment.feedback}</p>
                          </div>
                        )}
                        <div className="feedback-detail">
                          <span className="section-kicker">MISCONCEPTIONS</span>
                          <p>Resolved: {displayIds(followUpResult.assessment.resolved_misconception_ids)}</p>
                          <p>Remaining: {displayIds(followUpResult.assessment.remaining_misconception_ids)}</p>
                        </div>
                        <div className="demo-notice">
                          <Icon name="info" size={18} />
                          Mastery is not established. Follow-up assessment remains pending human review.
                        </div>
                      </div>
                    )}

                    {followUpResult.assessment?.assessment_status === 'completed_surface_only' && (
                      <>
                        <div className="feedback-detail-grid">
                          <div className="feedback-detail">
                            <span className="section-kicker">INITIAL ANSWER</span>
                            <strong>
                              {followUpResult.assessment.initial_assessment.supported_key_points}
                              {' / '}
                              {followUpResult.assessment.initial_assessment.total_key_points}
                              {' key points'}
                            </strong>
                            <p>
                              {Math.round(followUpResult.assessment.initial_assessment.surface_coverage_ratio * 100)}% surface coverage
                            </p>
                          </div>

                          <div className="feedback-detail">
                            <span className="section-kicker">FOLLOW-UP ANSWER</span>
                            <strong>
                              {followUpResult.assessment.follow_up_assessment.supported_key_points}
                              {' / '}
                              {followUpResult.assessment.follow_up_assessment.total_key_points}
                              {' key points'}
                            </strong>
                            <p>
                              {Math.round(followUpResult.assessment.follow_up_assessment.surface_coverage_ratio * 100)}% surface coverage
                            </p>
                          </div>
                        </div>

                        <div className="feedback-detail">
                          <span className="section-kicker">COMPARISON</span>
                          <strong>
                            {followUpResult.assessment.comparison.replaceAll('_', ' ')}
                          </strong>
                          <p>
                            Change in supported key points: {followUpResult.assessment.supported_key_points_delta > 0 ? '+' : ''}
                            {followUpResult.assessment.supported_key_points_delta}
                          </p>
                        </div>

                        <div className="demo-notice">
                          <Icon name="info" size={18} />
                          This is a lexical key-point coverage check, not a semantic understanding assessment.
                          Mastery has not been established.
                        </div>
                      </>
                    )}

                    {followUpResult.assessment?.assessment_status === 'inconclusive' && (
                      <div className="demo-notice">
                        <Icon name="info" size={18} />
                        The available text was insufficient for a reliable surface comparison. Mastery has not been established.
                      </div>
                    )}

                    {!followUpResult.assessment && (
                      <div className="demo-notice">
                        <Icon name="info" size={18} />
                        Demo response: no follow-up assessment was performed. Mastery has not been established.
                      </div>
                    )}
                  </div>
                )}
                {!result.evaluated && <div className="demo-notice"><Icon name="info" size={18} />The backend is not connected. This demo response does not evaluate your answer.</div>}
              </div>
            )}
            {error && <div className="error-banner">{error}</div>}
          </section>
          <div className="session-side-note"><Icon name="shield" size={18} /><p>Answer independently. One response does not establish mastery, and demo results are not saved as a real learner record.</p></div>
          <button className="text-button reset-session" onClick={resetSession}>Finish session and choose another question</button>
        </div>
      )}
    </div>
  );
}
