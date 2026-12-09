// Compte rendu facon greffier, commun a la page LEX-IA et a la page d'ecoute exportee (le serveur l'y insere).
// Le serveur produit le meme texte dans app.py (_diarized_transcript) : tests/fixtures/clerk_format.json
// fixe le resultat attendu, verifie des deux cotes.

function clerkClock(seconds) {
  const total = Math.floor(seconds);
  const hours = Math.floor(total / 3600);
  const clock = String(Math.floor(total % 3600 / 60)).padStart(2, '0') + ':' + String(total % 60).padStart(2, '0');
  return hours ? hours + ':' + clock : clock;
}

// Index des passages pendant lesquels deux voix parlent ensemble au moins une seconde.
function simultaneousIndexes(segments, overlaps) {
  const simultaneous = new Set();
  for (const { start, end } of overlaps || []) {
    if (end - start < 1) continue;
    const started = segments.findLastIndex(segment => segment.start <= start);
    simultaneous.add(Math.max(started, 0));
  }
  return simultaneous;
}

// Passages { start, text, speaker, simultaneous }. Sans voix detectees : un passage par ligne.
// Avec des voix : un paragraphe par prise de parole, "..." sur une prise de parole coupee en cours de phrase.
function clerkTranscript(segments) {
  if (!segments.some(segment => segment.speaker)) return segments.map(segment => segment.text).join('\n');
  const paragraphs = [];
  for (const segment of segments) {
    if (paragraphs.at(-1)?.speaker !== segment.speaker) {
      paragraphs.push({ speaker: segment.speaker, start: segment.start, parts: [] });
    }
    paragraphs.at(-1).parts.push(segment);
  }
  return paragraphs.map(({ speaker, start, parts }) => {
    const text = parts.map(({ text, simultaneous }, position) => {
      if (position === parts.length - 1 && !/[.?!…]$/.test(text)) text = text.replace(/[,;:\s]+$/, '') + '...';
      return text + (simultaneous ? ' (propos simultanés)' : '');
    }).join(' ');
    return String(speaker).toUpperCase() + ' (' + clerkClock(start) + ') : ' + text;
  }).join('\n\n');
}
