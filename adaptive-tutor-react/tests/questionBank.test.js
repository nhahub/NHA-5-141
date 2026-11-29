import test from 'node:test';
import assert from 'node:assert/strict';

globalThis.localStorage = (() => {
  const values = new Map();
  return {
    getItem(key) { return values.has(key) ? values.get(key) : null; },
    setItem(key, value) { values.set(key, String(value)); },
    removeItem(key) { values.delete(key); },
  };
})();

const {
  CONCEPTS,
  QUESTION_BANK,
  getNextDemoQuestion,
  getQuestionPoolSize,
  markDemoQuestionUsed,
  resetQuestionRotation,
} = await import('../src/data/questionBank.js');

test('every learning concept has a varied, non-empty question bank', () => {
  assert.equal(CONCEPTS.length, 4);
  for (const concept of CONCEPTS) {
    const questions = QUESTION_BANK[concept.id];
    assert.equal(questions.length, 8);
    assert.equal(new Set(questions.map((item) => item.id)).size, questions.length);
    assert.ok(questions.every((item) => item.prompt.trim().length > 30));
  }
});

test('questions do not repeat within a concept until the pool is exhausted', () => {
  resetQuestionRotation('GD_01');
  const seen = new Set();
  for (let index = 0; index < getQuestionPoolSize('GD_01'); index += 1) {
    const question = getNextDemoQuestion('GD_01');
    assert.ok(!seen.has(question.id), `Question repeated before pool exhaustion: ${question.id}`);
    seen.add(question.id);
    markDemoQuestionUsed('GD_01', question.id);
  }
  assert.equal(seen.size, 8);
});

test('the next cycle does not immediately repeat the last question', () => {
  const last = getNextDemoQuestion('GD_01');
  assert.ok(last);
  assert.notEqual(getNextDemoQuestion('GD_01', [last.id]).id, last.id);
});

test('preview navigation can cycle after every question has been previewed', () => {
  resetQuestionRotation('RC_01');
  const previews = QUESTION_BANK.RC_01.map((question) => question.id);
  const next = getNextDemoQuestion('RC_01', previews);
  assert.ok(next);
  assert.notEqual(next.id, previews.at(-1));
});
