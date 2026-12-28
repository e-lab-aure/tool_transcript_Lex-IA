const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

class Element {
  constructor() {
    this.style = {};
    this.dataset = {};
    this.children = [];
    this.events = {};
    this.value = '';
    this.open = false;
    this.classList = { add() {}, remove() {} };
  }
  addEventListener(name, handler) { this.events[name] = handler; }
  setAttribute() {}
  showModal() { this.open = true; }
  close() { this.open = false; }
  focus() {}
  scrollIntoView() {}
  appendChild(child) { this.children.push(child); }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  set innerHTML(_) { this.children = []; }
  get options() { return this.children; }
  get innerText() { return this.textContent; }
  set innerText(value) { this.textContent = value; }
  pause() {}
  querySelector(selector) {
    return this.children.find(child => '.' + child.className === selector || '#' + child.id === selector);
  }
  querySelectorAll(selector) { return this.children.filter(child => '.' + child.className === selector); }
}

const elements = new Map();
const storage = new Map();
const document = {
  getElementById(id) {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  },
  createElement: () => new Element(),
  addEventListener() {},
  querySelector: () => new Element(),
  querySelectorAll: () => [],
};
const context = vm.createContext({
  document, window: { addEventListener() {} }, AbortSignal, URL,
  localStorage: {
    getItem: key => storage.get(key), setItem: (key, value) => storage.set(key, value), removeItem: key => storage.delete(key),
  },
  Option: class { constructor(text, value) { Object.assign(this, { text, value }); } },
  fetch: async () => ({ ok: false, status: 404, json: async () => ({ error: 'Job expiré' }) }),
});
const html = fs.readFileSync('static/index.html', 'utf8');
vm.runInContext(fs.readFileSync('static/clerk.js', 'utf8'), context);
vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1], context);

function speakerRow(id, name, target = '') {
  return {
    dataset: { speakerId: id },
    querySelector: selector => ({ value: selector === '.speaker-name-input' ? name : target }),
  };
}

async function run() {
  vm.runInContext(`
    currentJob = {
      diarized: true,
      speakers: [{ id: 'a', label: 'Locuteur 1' }, { id: 'b', label: 'Locuteur 10' }],
      segments: [
        { start: 0, end: 1, text: 'Salut Locuteur 1.', speaker: 'Locuteur 1', speaker_id: 'a' },
        { start: 1, end: 2, text: 'Bonjour.', speaker: 'Locuteur 10', speaker_id: 'b' },
      ],
      diarization_raw_turns: [{ start: 0, end: 1, speaker: 'a' }, { start: 0.5, end: 2, speaker: 'b' }],
      diarization_overlaps: [{ start: 0.5, end: 1 }],
    };
  `, context);
  const transcript = document.getElementById('transcript-output');
  assert.equal(vm.runInContext("clipSeconds('1:02:03')", context), 3723);
  assert.equal(vm.runInContext("clipSeconds('12:30')", context), 750);
  assert.equal(vm.runInContext("Number.isNaN(clipSeconds('12:70'))", context), true);
  vm.runInContext(`urlInput.value = 'https://www.youtube.com/watch?v=test'`, context);
  document.getElementById('url-input').events.input();
  assert.equal(document.getElementById('download-tools').hidden, false);
  vm.runInContext("clipStart.value = '1:30'; clipEnd.value = '2:00'; updateClipSelection()", context);
  assert.equal(document.getElementById('clip-selection').hidden, false);
  assert.equal(document.getElementById('clip-summary').textContent, 'Extrait de 1:30 à 2:00');
  assert.equal(vm.runInContext('transcriptionOptions().clip_start', context), 90);
  vm.runInContext("setFile({ name: 'extrait.wav', size: 1024 })", context);
  assert.equal(document.getElementById('url-input').value, '');
  assert.equal(document.getElementById('clip-selection').hidden, true);
  assert.equal(document.getElementById('download-tools').hidden, true);
  document.querySelectorAll = () => [speakerRow('a', 'Alice'), speakerRow('b', 'Bob')];
  vm.runInContext('saveNames()', context);
  assert.match(transcript.value, /ALICE \(\d\d:\d\d\) : Salut Locuteur 1\./);
  assert.match(transcript.value, /BOB \(\d\d:\d\d\) : Bonjour\./);

  document.querySelectorAll = () => [speakerRow('a', '', 'b'), speakerRow('b', '', 'a')];
  vm.runInContext('saveNames()', context);
  assert.match(document.getElementById('speaker-error').textContent, /boucle/);
  assert.match(transcript.value, /BOB \(/);

  vm.runInContext("openViewer(currentJob, 'test')", context);
  const overlapTools = document.getElementById('viewer-overlap-tools');
  const overlapSelect = document.getElementById('viewer-overlap-select');
  const audio = document.getElementById('viewer-audio');
  assert.equal(overlapTools.hidden, false);
  assert.equal(overlapSelect.options[0].text, '00:00.50 à 00:01.00');
  audio.play = async () => {};
  overlapSelect.value = '0';
  vm.runInContext('playOverlap()', context);
  assert.equal(audio.currentTime, 0.5);
  assert.equal(vm.runInContext('passageEnd', context), 1);
  document.getElementById('viewer-next-review').events.click();
  assert.match(document.getElementById('viewer-review-status').textContent, /Paroles simultanées/);
  document.getElementById('viewer-mark-reviewed').events.click();
  assert.equal(document.getElementById('viewer-next-review').hidden, true);
  const viewer = document.getElementById('viewer-body');
  const firstText = () => viewer.children[0].querySelector('.vseg-text');
  firstText().innerText = 'Correction conservée.';
  viewer.children[1].querySelector('.vseg-text').innerText = 'Bonjour.';
  vm.runInContext("closeViewer(); openViewer(currentJob, 'test')", context);
  assert.equal(firstText().textContent, 'Correction conservée.');
  assert.match(transcript.value, /BOB \(00:01\) : Bonjour\./);

  const speakerSelect = viewer.children[0].querySelector('.vseg-meta').children[1];
  speakerSelect.value = 'b';
  speakerSelect.events.change();
  assert.match(transcript.value, /BOB \(\d\d:\d\d\) : Correction conservée\./);
  vm.runInContext('undoSpeakerChange()', context);
  assert.match(transcript.value, /ALICE \(\d\d:\d\d\) : Correction conservée\./);
  document.querySelectorAll = () => [speakerRow('a', 'Alice', 'b'), speakerRow('b', 'Bob')];
  vm.runInContext('saveNames()', context);
  assert.match(transcript.value, /BOB \(\d\d:\d\d\) : Correction conservée\./);
  vm.runInContext('undoSpeakerChange()', context);
  assert.match(transcript.value, /ALICE \(\d\d:\d\d\) : Correction conservée\./);
  const filter = document.getElementById('viewer-speaker-filter');
  filter.value = 'b';
  filter.events.change();
  assert.equal(viewer.children[0].hidden, true);
  assert.equal(viewer.children[1].hidden, false);
  filter.value = '';
  filter.events.change();

  vm.runInContext(`
    Object.assign(currentJob, { audio_available: true, rediarize_available: true });
    currentVoiceJobId = 'test';
    Object.assign(currentJob.speakers[1], { clip_start: 5, clip_end: 8 });
    renderViewerSegments();
  `, context);
  assert.equal(document.getElementById('viewer-voice-review').hidden, false);
  const reference = document.getElementById('viewer-reference-list').children[0].children[1].children[0];
  reference.checked = true;
  reference.onchange();
  const baselineFetch = context.fetch;
  context.fetch = async (url, options) => {
    const suggestion = { kind: 'passage', index: 0, from: 'a', to: 'b',
      passage: { start: 0, end: 1 }, reference: { start: 5, end: 7 } };
    const replies = {
      '/review-voices/test': { job_id: 'review' },
      '/status/review?summary=1': { status: 'done' },
      '/status/review': { voice_review: { reference_speakers: ['a', 'b'], checked_passages: 2,
        suggestions: [suggestion], uncertain_passages: [{ index: 1, from: 'b' }] } },
    };
    if (url === '/review-voices/test') assert.deepEqual(JSON.parse(options.body), { analysis_id: 'test', confirmed: ['b'] });
    assert.ok(replies[url], url);
    return { ok: true, json: async () => replies[url] };
  };
  await vm.runInContext('checkVoices()', context);
  assert.match(document.getElementById('viewer-voice-review-status').textContent, /attribuer à Bob/);
  vm.runInContext('playNextReview()', context);
  assert.match(document.getElementById('viewer-review-status').textContent, /Attribution de voix incertaine/);
  vm.runInContext("playVoiceSuggestion('reference')", context);
  assert.equal(audio.currentTime, 5);
  vm.runInContext('decideVoiceSuggestion(false)', context);
  assert.match(transcript.value, /ALICE \(\d\d:\d\d\) : Correction conservée\./);
  await vm.runInContext('checkVoices()', context);
  vm.runInContext('decideVoiceSuggestion(true)', context);
  assert.match(transcript.value, /BOB \(\d\d:\d\d\) : Correction conservée\./);
  vm.runInContext('undoSpeakerChange()', context);
  assert.match(transcript.value, /ALICE \(\d\d:\d\d\) : Correction conservée\./);
  context.fetch = baselineFetch;

  const result = vm.runInContext(`({
      segments: currentJob.segments.map(s => ({ ...s, text: 'Ancien texte', speaker_id: 'c', speaker: 'Locuteur 1' })),
      speakers: [{ id: 'c', label: 'Locuteur 1' }],
      diarization_turns: [{ start: 0, end: 2, speaker: 'c' }],
      diarization_raw_turns: [{ start: 0, end: 2, speaker: 'c' }],
      diarization_overlaps: [],
      speaker_options: { max_speakers: 2 },
  })`, context);
  const expiredFetch = context.fetch;
  const requests = [];
  context.fetch = async (url, options) => {
    requests.push(url);
    const replies = {
      '/rediarize/test': { job_id: 'new-analysis' },
      '/status/new-analysis?summary=1': { status: 'done' },
      '/status/new-analysis': result,
      '/voice-signatures/test': { model: 'local', voices: { a: [1, 0], b: [0, 1] } },
      '/voice-signatures/new-analysis': { model: 'local', voices: { c: [1, 0] } },
    };
    assert.ok(replies[url], url);
    if (url === '/rediarize/test') assert.deepEqual(JSON.parse(options.body), { max_speakers: 2 });
    return { ok: true, json: async () => replies[url] };
  };
  document.getElementById('viewer-count-mode').value = 'max_speakers';
  Object.assign(document.getElementById('viewer-count'), { valueAsNumber: 2, reportValidity: () => true });
  vm.runInContext('currentJob.rediarize_available = true', context);
  await vm.runInContext('rediarizeViewer()', context);
  assert.equal(requests.length, 5);
  context.fetch = expiredFetch;
  assert.match(transcript.value, /LOCUTEUR 1 \(\d\d:\d\d\) : Correction conservée\./);
  assert.doesNotMatch(transcript.value, /Ancien texte/);
  const json = JSON.parse(vm.runInContext("serializeTranscript('json')", context));
  assert.equal(overlapTools.hidden, true);
  assert.deepEqual(json.diarization_raw_turns, [{ start: 0, end: 2, speaker: 'c' }]);
  assert.deepEqual(json.diarization_overlaps, []);
  assert.deepEqual(json.speaker_options, { max_speakers: 2 });
  assert.deepEqual(json.segments[0], {
    start: 0, end: 1, speaker: 'Locuteur 1', speaker_id: 'c', text: 'Correction conservée.',
  });
  vm.runInContext(`currentJob.segments.push({start: 3601.234, end: 3603, text: 'A & <B>'})`, context);
  const srt = vm.runInContext("serializeTranscript('srt')", context);
  const vtt = vm.runInContext("serializeTranscript('vtt')", context);
  assert.match(srt, /^1\n00:00:00,000 --> 00:00:01,000\nCorrection conservée\./);
  assert.match(srt, /3\n01:00:01,234 --> 01:00:03,000\nA & <B>/);
  assert.match(vtt, /^WEBVTT\n\n00:00:00\.000 --> 00:00:01\.000/);
  assert.match(vtt, /01:00:01\.234 --> 01:00:03\.000\nA &amp; &lt;B&gt;/);
  vm.runInContext('currentJob.segments.pop(); undoSpeakerChange()', context);
  assert.match(transcript.value, /ALICE \(\d\d:\d\d\) : Correction conservée\./);
  assert.equal(overlapTools.hidden, false);
  const restored = JSON.parse(vm.runInContext("serializeTranscript('json')", context));
  assert.deepEqual(restored.diarization_overlaps, [{ start: 0.5, end: 1 }]);
  assert.equal(restored.diarization_raw_turns.length, 2);

  context.fetch = async url => {
    assert.equal(url, '/voice-signatures/test');
    return { ok: true, json: async () => ({ model: 'local', voices: { a: [1, 0], b: [.76, .65] } }) };
  };
  await vm.runInContext("enrollVoice('test', 'a', { value: 'Alice' }, {})", context);
  await vm.runInContext("enrollVoice('test', 'a', { value: 'Alice' }, {})", context);
  assert.equal(vm.runInContext('loadVoiceProfiles()[0].samples.length', context), 1);
  const { names, ambiguous } = await vm.runInContext("recognizedVoices(currentJob, 'test')", context);
  assert.equal(names.size, 1);
  assert.equal(names.get('a'), 'Alice');
  assert.equal(ambiguous.has('b'), true);
  assert.equal(vm.runInContext(`strongestNames(new Map([
    ['a', [{name: 'Alice', score: .97}]], ['b', [{name: 'Alice', score: .94}]],
  ]), .8, .1).size`, context), 0);
  assert.equal(vm.runInContext(`carriedSpeakerNames([
    {speaker_id: 'new-a'}, {speaker_id: 'new-b'},
  ]).get('new-a')`, context), 'Alice');
  vm.runInContext("updateVoiceProfile('Alice', 'Animatrice')", context);
  assert.equal(vm.runInContext('loadVoiceProfiles()[0].name', context), 'Animatrice');
  vm.runInContext("updateVoiceProfile('Animatrice', null)", context);
  assert.equal(vm.runInContext('loadVoiceProfiles().length', context), 0);
  context.fetch = expiredFetch;

  vm.runInContext("closeViewer(); currentJobId = 'test'; saveDraft(resultFeedback)", context);
  assert.match(document.getElementById('result-feedback').textContent, /Brouillon enregistré/);
  assert.equal(document.getElementById('btn-open-draft').hidden, false);
  vm.runInContext("currentJob = null; currentJobId = null; speakerNames = new Map()", context);
  await vm.runInContext('openDraft()', context);
  assert.match(transcript.value, /ALICE \(\d\d:\d\d\) : Correction conservée\./);
  assert.equal(vm.runInContext('currentJob.audio_available', context), false);
  assert.equal(vm.runInContext('currentVoiceJobId', context), null);
  assert.match(document.getElementById('result-feedback').textContent, /audio est indisponible/);

  // Telechargement puis transcription du meme fichier : proposee avant (case) et apres (bouton).
  const downloadFetch = context.fetch;
  const sent = [];
  context.setTimeout = handler => { handler(); };
  context.clearTimeout = () => {};
  context.fetch = async (url, options) => {
    if (options?.method === 'POST') sent.push([url, JSON.parse(options.body)]);
    const replies = {
      '/download-video': { job_id: 'son' }, '/transcribe': { job_id: 'texte' },
      '/status/son?summary=1': { kind: 'video', status: 'done', title: 'Podcast', audio_only: true, video_ext: 'm4a' },
      '/status/texte?summary=1': { kind: 'transcription', status: 'error', error: 'fin du test' },
    };
    return { ok: true, json: async () => replies[url] };
  };
  const settle = () => new Promise(resolve => setImmediate(() => setImmediate(resolve)));
  vm.runInContext('transcriptDirty = false; setSubmitsDisabled(false)', context);
  document.getElementById('url-input').value = 'https://a.b/v';
  document.getElementById('lang-select').value = 'fr';
  document.getElementById('video-quality').value = 'audio';
  document.getElementById('toggle-download-transcribe').checked = false;
  await vm.runInContext('startVideoDownload()', context);
  await settle();
  assert.deepEqual(sent, [['/download-video', { url: 'https://a.b/v', quality: 'audio' }]]);
  assert.match(document.getElementById('video-heading').textContent, /audio/);
  await document.getElementById('btn-video-transcribe').onclick();
  assert.equal(sent[1][0], '/transcribe');
  assert.equal(sent[1][1].video_job_id, 'son');
  assert.equal(sent[1][1].language, 'fr');
  await settle();
  sent.length = 0;
  document.getElementById('toggle-download-transcribe').checked = true;
  await vm.runInContext('startVideoDownload()', context);
  await settle();
  assert.deepEqual(sent.map(([url]) => url), ['/download-video', '/transcribe']);
  await settle();
  context.fetch = downloadFetch;

  await vm.runInContext("setSubmitsDisabled(true); startPolling('expired')", context);
  assert.equal(document.getElementById('btn-submit').disabled, false);
  assert.equal(document.getElementById('error-msg').textContent, 'Job expiré');
  assert.equal(storage.has('lexia-last-job-v1'), false);
  // Meme fichier de reference que tests/test_app.py : clerk.js et le serveur produisent le meme texte.
  const clerk = JSON.parse(fs.readFileSync('tests/fixtures/clerk_format.json', 'utf8'));
  context.clerkCase = clerk;
  vm.runInContext(`
    speakerNames = new Map();
    currentJob = {
      diarized: true,
      speakers: [{ id: 'p', label: 'Locuteur 1' }, { id: 'q', label: 'Locuteur 2' }],
      segments: clerkCase.segments.map(segment => ({ ...segment, speaker_id: segment.speaker.endsWith('1') ? 'p' : 'q' })),
      diarization_overlaps: clerkCase.overlaps,
    };
  `, context);
  assert.equal(vm.runInContext('editedTranscript()', context), clerk.expected);
  console.log('Tests du lecteur, des locuteurs et du suivi réussis.');
}

run().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
