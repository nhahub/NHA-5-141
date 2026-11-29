import { getNextDemoQuestion, markDemoQuestionUsed } from '../data/questionBank.js';

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000/api/v1').replace(/\/$/, '');
export const DEMO_MODE = import.meta.env.VITE_DEMO_MODE === 'true';

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...options,
    headers: {
      'Content-Type': 'application/json',
      ...(options.headers || {}),
    },
  });

  const contentType = response.headers.get('content-type') || '';
  const body = contentType.includes('application/json') ? await response.json() : await response.text();

  if (!response.ok) {
    const detail = typeof body === 'object' ? body?.detail : null;
    const message = typeof detail === 'string' ? detail : detail?.message || `API request failed (${response.status})`;
    throw new Error(message);
  }
  return body;
}

export async function checkApiHealth() {
  if (DEMO_MODE) return { status: 'demo', message: 'The app is running with the local rotating question bank. Python model evaluation is not connected yet.' };
  return request('/health');
}

export async function createLearningSession({ conceptId, question }) {
  if (DEMO_MODE) {
    const selectedQuestion = question || getNextDemoQuestion(conceptId);
    markDemoQuestionUsed(conceptId, selectedQuestion.id);
    return {
      session_id: `DEMO-${Date.now()}`,
      concept_id: conceptId,
      question_id: selectedQuestion.id,
      question_text: selectedQuestion.prompt,
      difficulty: selectedQuestion.difficulty,
      skill: selectedQuestion.skill,
      status: 'created_demo',
      question_source: 'local_rotating_demo_bank',
    };
  }

  // The API issues a fresh question from the project's question dataset.
  // The frontend deliberately does not send a fixed question prompt in live mode.
  return request('/sessions', {
    method: 'POST',
    body: JSON.stringify({ concept_id: conceptId }),
  });
}

export async function submitStudentAnswer(sessionId, answerText) {
  if (DEMO_MODE) {
    return {
      session_id: sessionId,
      status: 'received_demo',
      evaluated: false,
      message: 'Your answer was received in demo mode. Python models are not running because the backend is not connected yet.',
    };
  }

  return request(`/sessions/${encodeURIComponent(sessionId)}/answers`, {
    method: 'POST',
    body: JSON.stringify({ answer_text: answerText }),
  });
}

export async function submitFollowUpAnswer(sessionId, followUpAnswer) {
  if (DEMO_MODE) {
    return { session_id: sessionId, status: 'received_demo', evaluated: false, mastery_status: 'not_established', message: 'Your follow-up response was saved in demo mode. It has not been scored.' };
  }
  return request(`/sessions/${encodeURIComponent(sessionId)}/follow-up`, {
    method: 'POST',
    body: JSON.stringify({ follow_up_answer: followUpAnswer }),
  });
}

export async function getSessionHistory() {
  if (DEMO_MODE) return { sessions: [] };
  return request('/history');
}

export async function getSessionDetails(sessionId) {
  if (DEMO_MODE) return null;

  if (typeof sessionId !== 'string' || !sessionId.trim()) {
    throw new Error('A valid session ID is required to load the saved report.');
  }

  return request(`/sessions/${encodeURIComponent(sessionId.trim())}`);
}

export async function getLearningProgress() {
  if (DEMO_MODE) {
    return { mode: 'demo', sessions: [], mastery: 'not_established' };
  }
  return request('/progress');
}

export { API_BASE_URL };
