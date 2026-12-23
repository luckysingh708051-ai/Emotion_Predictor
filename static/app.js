(() => {
  'use strict';

  const STORAGE_KEYS = {
    theme: 'emotion_ui_theme',
    history: 'emotion_ui_history_v1',
  };
  const MAX_HISTORY = 12;

  const EMOTIONS = {
    sadness: {
      label: 'Sadness',
      colorVar: 'var(--emo-sadness)',
      bgVar: 'var(--emo-sadness-bg)',
      icon: '<svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M8.5 16c1-1.3 2.2-2 3.5-2s2.5.7 3.5 2"/><circle cx="9" cy="10" r="1" fill="currentColor" stroke="none"/><circle cx="15" cy="10" r="1" fill="currentColor" stroke="none"/></svg>',
    },
    joy: {
      label: 'Joy',
      colorVar: 'var(--emo-joy)',
      bgVar: 'var(--emo-joy-bg)',
      icon: '<svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M8 14c1 1.8 2.3 2.7 4 2.7s3-.9 4-2.7"/><circle cx="9" cy="10" r="1" fill="currentColor" stroke="none"/><circle cx="15" cy="10" r="1" fill="currentColor" stroke="none"/></svg>',
    },
    love: {
      label: 'Love',
      colorVar: 'var(--emo-love)',
      bgVar: 'var(--emo-love-bg)',
      icon: '<svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20.5s-7-4.4-9.2-8.4C1.2 9.2 2.8 5.5 6.4 5c2.2-.3 4.2.9 5.6 2.8C13.4 5.9 15.4 4.7 17.6 5c3.6.5 5.2 4.2 3.6 7.1-2.2 4-9.2 8.4-9.2 8.4Z"/></svg>',
    },
    anger: {
      label: 'Anger',
      colorVar: 'var(--emo-anger)',
      bgVar: 'var(--emo-anger-bg)',
      icon: '<svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M8.5 16c1-1.2 2.2-1.8 3.5-1.8s2.5.6 3.5 1.8"/><path d="M7.5 8.8 10.5 10.3"/><path d="M16.5 8.8 13.5 10.3"/></svg>',
    },
    fear: {
      label: 'Fear',
      colorVar: 'var(--emo-fear)',
      bgVar: 'var(--emo-fear-bg)',
      icon: '<svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><ellipse cx="12" cy="15.5" rx="2.6" ry="1.8"/><circle cx="9" cy="10" r="1" fill="currentColor" stroke="none"/><circle cx="15" cy="10" r="1" fill="currentColor" stroke="none"/></svg>',
    },
    surprise: {
      label: 'Surprise',
      colorVar: 'var(--emo-surprise)',
      bgVar: 'var(--emo-surprise-bg)',
      icon: '<svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><circle cx="12" cy="15.8" r="1.9"/><path d="M7.8 8.3a3 3 0 0 1 2.4-.7"/><path d="M16.2 8.3a3 3 0 0 0-2.4-.7"/><circle cx="9" cy="10.5" r="1" fill="currentColor" stroke="none"/><circle cx="15" cy="10.5" r="1" fill="currentColor" stroke="none"/></svg>',
    },
  };

  const EXAMPLES = [
    { key: 'joy', label: 'Joy', text: "I'm feeling so joyful, proud, and excited about how everything turned out today!" },
    { key: 'sadness', label: 'Sadness', text: 'I feel completely drained, lonely, and heartbroken after saying goodbye.' },
    { key: 'love', label: 'Love', text: 'I feel so deeply loved, cherished, and grateful to have you in my life.' },
    { key: 'anger', label: 'Anger', text: 'I am furious and frustrated that they broke their promise again without caring.' },
    { key: 'fear', label: 'Fear', text: "I'm honestly terrified and anxious about what might happen tomorrow morning." },
    { key: 'surprise', label: 'Surprise', text: 'Wow, I am completely shocked and stunned by that unexpected announcement!' },
  ];

  const SAMPLE_BATCH = [
    "I'm thrilled that our team finally shipped the release on time!",
    'I feel empty and miserable sitting alone in this quiet apartment.',
    'She always makes me feel deeply loved, safe, and understood.',
    'That unfair decision left me bitter, annoyed, and furious.',
    "I'm really worried and frightened about the test results.",
    'I was totally stunned when everyone jumped out for the surprise party!',
  ];

  // State
  let lastResult = null;
  let lastBatchResponse = null;
  let probSort = 'desc';
  let historyItems = loadHistory();
  let modelInfoCache = null;

  // DOM refs
  const el = {
    ambientGlow: document.getElementById('ambientGlow'),
    statusPill: document.getElementById('statusPill'),
    statusText: document.getElementById('statusText'),
    themeToggle: document.getElementById('themeToggle'),
    modelInfoBtn: document.getElementById('modelInfoBtn'),
    modelDialog: document.getElementById('modelDialog'),
    modelDialogBody: document.getElementById('modelDialogBody'),
    closeDialogBtn: document.getElementById('closeDialogBtn'),
    errorBanner: document.getElementById('errorBanner'),
    errorMessage: document.getElementById('errorMessage'),
    errorDismiss: document.getElementById('errorDismiss'),
    tabSingle: document.getElementById('tabSingle'),
    tabBatch: document.getElementById('tabBatch'),
    panelSingle: document.getElementById('panelSingle'),
    panelBatch: document.getElementById('panelBatch'),
    singleForm: document.getElementById('singleForm'),
    textInput: document.getElementById('textInput'),
    inputStats: document.getElementById('inputStats'),
    normalizeToggle: document.getElementById('normalizeToggle'),
    analyzeBtn: document.getElementById('analyzeBtn'),
    clearBtn: document.getElementById('clearBtn'),
    exampleChips: document.getElementById('exampleChips'),
    emotionLegend: document.getElementById('emotionLegend'),
    emptyState: document.getElementById('emptyState'),
    resultStack: document.getElementById('resultStack'),
    heroResult: document.getElementById('heroResult'),
    heroIcon: document.getElementById('heroIcon'),
    heroLabel: document.getElementById('heroLabel'),
    heroDesc: document.getElementById('heroDesc'),
    heroConfidence: document.getElementById('heroConfidence'),
    heroCertainty: document.getElementById('heroCertainty'),
    heroRunnerUp: document.getElementById('heroRunnerUp'),
    heroLatency: document.getElementById('heroLatency'),
    copyResultBtn: document.getElementById('copyResultBtn'),
    sortToggleBtn: document.getElementById('sortToggleBtn'),
    probsList: document.getElementById('probsList'),
    tokenSummary: document.getElementById('tokenSummary'),
    seqMeterFill: document.getElementById('seqMeterFill'),
    seqUsedLabel: document.getElementById('seqUsedLabel'),
    seqCoverageLabel: document.getElementById('seqCoverageLabel'),
    tokenPills: document.getElementById('tokenPills'),
    historyEmpty: document.getElementById('historyEmpty'),
    historyList: document.getElementById('historyList'),
    clearHistoryBtn: document.getElementById('clearHistoryBtn'),
    batchInput: document.getElementById('batchInput'),
    batchFileInput: document.getElementById('batchFileInput'),
    loadSampleBatchBtn: document.getElementById('loadSampleBatchBtn'),
    runBatchBtn: document.getElementById('runBatchBtn'),
    clearBatchBtn: document.getElementById('clearBatchBtn'),
    batchLineCount: document.getElementById('batchLineCount'),
    batchResults: document.getElementById('batchResults'),
    kpiTotal: document.getElementById('kpiTotal'),
    kpiDominant: document.getElementById('kpiDominant'),
    kpiConfidence: document.getElementById('kpiConfidence'),
    kpiLatency: document.getElementById('kpiLatency'),
    batchDistribution: document.getElementById('batchDistribution'),
    batchTableBody: document.getElementById('batchTableBody'),
    exportCsvBtn: document.getElementById('exportCsvBtn'),
  };

  function showError(msg) {
    el.errorMessage.textContent = msg;
    el.errorBanner.hidden = false;
  }

  function clearError() {
    el.errorBanner.hidden = true;
    el.errorMessage.textContent = '';
  }

  function createEmotionTag(key, label) {
    const meta = EMOTIONS[key] || { colorVar: 'var(--text-muted)', bgVar: 'var(--surface-subtle)', label };
    const tag = document.createElement('span');
    tag.className = 'emotion-tag';
    tag.style.background = meta.bgVar;
    tag.style.color = meta.colorVar;
    const dot = document.createElement('span');
    dot.className = 'chip-dot';
    dot.style.background = meta.colorVar;
    const text = document.createTextNode(label || meta.label);
    tag.append(dot, text);
    return tag;
  }

  function loadHistory() {
    try {
      const raw = localStorage.getItem(STORAGE_KEYS.history);
      const parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  function saveHistory() {
    try {
      localStorage.setItem(STORAGE_KEYS.history, JSON.stringify(historyItems.slice(0, MAX_HISTORY)));
    } catch {
      // Ignore storage quota issues
    }
  }

  function updateInputStats() {
    const val = el.textInput.value;
    const words = val.trim() ? val.trim().split(/\s+/).length : 0;
    el.inputStats.textContent = `${words} ${words === 1 ? 'word' : 'words'} · ${val.length} chars`;
  }

  function updateBatchCount() {
    const lines = getBatchLines();
    el.batchLineCount.textContent = `${lines.length} ${lines.length === 1 ? 'line' : 'lines'} ready`;
  }

  function getBatchLines() {
    return el.batchInput.value
      .split(/\r?\n/)
      .map((line) => line.trim())
      .filter(Boolean);
  }

  function renderExamplesAndLegend() {
    el.exampleChips.innerHTML = '';
    EXAMPLES.forEach((ex) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'example-chip';
      const dot = document.createElement('span');
      dot.className = 'chip-dot';
      dot.style.background = EMOTIONS[ex.key].colorVar;
      btn.append(dot, document.createTextNode(ex.label));
      btn.addEventListener('click', () => {
        el.textInput.value = ex.text;
        updateInputStats();
        runSinglePrediction(ex.text);
      });
      el.exampleChips.appendChild(btn);
    });

    el.emotionLegend.innerHTML = '';
    Object.entries(EMOTIONS).forEach(([key, meta]) => {
      el.emotionLegend.appendChild(createEmotionTag(key, meta.label));
    });
  }

  function renderProbabilities(result) {
    const list = probSort === 'desc' ? result.sorted_probabilities : result.probabilities;
    el.probsList.innerHTML = '';
    list.forEach((item) => {
      const meta = EMOTIONS[item.key];
      const row = document.createElement('div');
      row.className = 'prob-row' + (item.key === result.predicted_emotion ? ' is-top' : '');
      row.style.setProperty('--row-color', meta.colorVar);

      const label = document.createElement('div');
      label.className = 'prob-label';
      const dot = document.createElement('span');
      dot.className = 'chip-dot';
      dot.style.background = meta.colorVar;
      label.append(dot, document.createTextNode(item.label));

      const track = document.createElement('div');
      track.className = 'prob-track';
      track.setAttribute('role', 'progressbar');
      track.setAttribute('aria-label', `${item.label} probability`);
      track.setAttribute('aria-valuemin', '0');
      track.setAttribute('aria-valuemax', '100');
      track.setAttribute('aria-valuenow', String(item.percent));

      const fill = document.createElement('div');
      fill.className = 'prob-fill';
      track.appendChild(fill);

      const val = document.createElement('span');
      val.className = 'prob-value';
      val.textContent = `${item.percent.toFixed(1)}%`;

      row.append(label, track, val);
      el.probsList.appendChild(row);

      requestAnimationFrame(() => {
        fill.style.width = `${Math.max(item.percent, item.percent > 0 ? 1.2 : 0)}%`;
      });
    });
  }

  function renderTokenAnalysis(ta) {
    el.tokenSummary.textContent = `${ta.known_count} known · ${ta.oov_count} unknown`;
    const usedPct = Math.min(100, (ta.used_slots / ta.max_slots) * 100);
    el.seqMeterFill.style.width = `${usedPct}%`;
    el.seqMeterFill.classList.toggle('is-full', ta.truncated_count > 0);
    el.seqUsedLabel.textContent =
      ta.truncated_count > 0
        ? `${ta.used_slots} / ${ta.max_slots} slots (${ta.truncated_count} truncated)`
        : `${ta.used_slots} / ${ta.max_slots} slots used (${ta.padding_slots} padded)`;
    el.seqCoverageLabel.textContent = `${ta.coverage_pct.toFixed(1)}% in vocabulary`;

    el.tokenPills.innerHTML = '';
    if (!ta.tokens.length) {
      const empty = document.createElement('span');
      empty.className = 'muted-inline';
      empty.style.fontSize = '0.8rem';
      empty.textContent = 'No tokens extracted after filtering punctuation.';
      el.tokenPills.appendChild(empty);
      return;
    }

    ta.tokens.forEach((tok) => {
      const pill = document.createElement('span');
      pill.className = 'token-pill';
      if (tok.status === 'oov' || tok.status === 'truncated_oov') pill.classList.add('is-oov');
      if (tok.truncated) pill.classList.add('is-truncated');

      const wordNode = document.createTextNode(tok.word);
      const idEl = document.createElement('small');
      idEl.textContent = tok.token_id !== null ? `#${tok.token_id}` : '<unk>';
      pill.append(wordNode, idEl);
      pill.title = tok.truncated
        ? 'Beyond max sequence length (50) — truncated'
        : tok.token_id !== null
          ? `Vocabulary index ${tok.token_id}`
          : 'Not in top-10,000 vocabulary — mapped to <unk>';
      el.tokenPills.appendChild(pill);
    });

    if (ta.tokens_clipped) {
      const more = document.createElement('span');
      more.className = 'muted-inline';
      more.style.fontSize = '0.76rem';
      more.textContent = '…additional tokens hidden';
      el.tokenPills.appendChild(more);
    }
  }

  function renderSingleResult(result) {
    lastResult = result;
    const meta = EMOTIONS[result.predicted_emotion];

    el.emptyState.hidden = true;
    el.resultStack.hidden = false;

    el.heroResult.setAttribute('data-emotion', result.predicted_emotion);
    el.ambientGlow.style.setProperty('--glow-color', meta.colorVar);
    el.heroIcon.innerHTML = meta.icon;
    el.heroLabel.textContent = result.predicted_label;

    const classObj = result.probabilities.find((p) => p.key === result.predicted_emotion);
    el.heroDesc.textContent = classObj ? classObj.description : '';
    el.heroConfidence.textContent = `${result.confidence.toFixed(1)}%`;

    el.heroCertainty.textContent = `${result.certainty} certainty`;
    el.heroCertainty.className = 'certainty-pill is-' + result.certainty.toLowerCase();

    el.heroRunnerUp.textContent = `Runner-up: ${result.runner_up.label} (${result.runner_up.confidence.toFixed(1)}%) · Margin +${result.margin_pct.toFixed(1)} pts`;
    el.heroLatency.textContent = result.inference_ms != null ? `${result.inference_ms.toFixed(1)} ms` : 'cached';

    renderProbabilities(result);
    renderTokenAnalysis(result.token_analysis);
  }

  function addToHistory(result) {
    const entry = {
      id: Date.now() + Math.random().toString(16).slice(2, 6),
      text: result.text,
      predicted_emotion: result.predicted_emotion,
      predicted_label: result.predicted_label,
      confidence: result.confidence,
      timestamp: new Date().toISOString(),
      result,
    };
    historyItems = [entry, ...historyItems.filter((h) => h.text !== result.text)].slice(0, MAX_HISTORY);
    saveHistory();
    renderHistory();
  }

  function renderHistory() {
    el.historyList.innerHTML = '';
    const hasItems = historyItems.length > 0;
    el.historyEmpty.hidden = hasItems;
    el.clearHistoryBtn.hidden = !hasItems;

    historyItems.forEach((item) => {
      const li = document.createElement('li');
      li.className = 'history-item';
      li.setAttribute('tabindex', '0');
      li.setAttribute('role', 'button');

      const tag = createEmotionTag(item.predicted_emotion, item.predicted_label);
      const text = document.createElement('span');
      text.className = 'history-text';
      text.textContent = item.text;

      const conf = document.createElement('span');
      conf.className = 'history-conf';
      conf.textContent = `${item.confidence.toFixed(1)}%`;

      const removeBtn = document.createElement('button');
      removeBtn.type = 'button';
      removeBtn.className = 'history-remove';
      removeBtn.setAttribute('aria-label', 'Remove item from history');
      removeBtn.textContent = '×';
      removeBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        historyItems = historyItems.filter((h) => h.id !== item.id);
        saveHistory();
        renderHistory();
      });

      const restore = () => {
        el.textInput.value = item.text;
        updateInputStats();
        if (item.result) {
          renderSingleResult(item.result);
        } else {
          runSinglePrediction(item.text);
        }
      };

      li.addEventListener('click', restore);
      li.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          restore();
        }
      });

      li.append(tag, text, conf, removeBtn);
      el.historyList.appendChild(li);
    });
  }

  async function runSinglePrediction(rawText) {
    const text = (rawText ?? el.textInput.value).trim();
    if (!text) {
      showError('Please enter some text before analyzing.');
      el.textInput.focus();
      return;
    }

    clearError();
    el.analyzeBtn.classList.add('is-loading');
    el.analyzeBtn.disabled = true;

    try {
      const resp = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text,
          normalize_contractions: el.normalizeToggle.checked,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || 'Prediction request failed.');
      renderSingleResult(data);
      addToHistory(data);
    } catch (err) {
      showError(err.message || 'Unable to reach the prediction server.');
    } finally {
      el.analyzeBtn.classList.remove('is-loading');
      el.analyzeBtn.disabled = false;
    }
  }

  async function runBatchPrediction() {
    const lines = getBatchLines();
    if (!lines.length) {
      showError('Enter at least one non-empty line for batch analysis.');
      el.batchInput.focus();
      return;
    }
    if (lines.length > 100) {
      showError('Batch limit is 100 lines per run. Please split your input.');
      return;
    }

    clearError();
    el.runBatchBtn.classList.add('is-loading');
    el.runBatchBtn.disabled = true;

    try {
      const resp = await fetch('/api/predict/batch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          texts: lines,
          normalize_contractions: el.normalizeToggle.checked,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || 'Batch prediction failed.');
      lastBatchResponse = data;
      renderBatchResults(data);
    } catch (err) {
      showError(err.message || 'Unable to reach the prediction server.');
    } finally {
      el.runBatchBtn.classList.remove('is-loading');
      el.runBatchBtn.disabled = false;
    }
  }

  function renderBatchResults(data) {
    el.batchResults.hidden = false;
    el.kpiTotal.textContent = String(data.total);
    el.kpiDominant.textContent = `${data.dominant_emotion.label} (${data.dominant_emotion.count})`;
    el.kpiDominant.style.color = EMOTIONS[data.dominant_emotion.key]?.colorVar || '';
    el.kpiConfidence.textContent = `${data.average_confidence.toFixed(1)}%`;
    el.kpiLatency.textContent = `${data.inference_ms.toFixed(1)} ms`;

    el.batchDistribution.innerHTML = '';
    const sortedDist = [...data.distribution].sort((a, b) => b.count - a.count);
    sortedDist.forEach((item) => {
      const meta = EMOTIONS[item.key];
      const row = document.createElement('div');
      row.className = 'prob-row' + (item.key === data.dominant_emotion.key && item.count > 0 ? ' is-top' : '');
      row.style.setProperty('--row-color', meta.colorVar);

      const label = document.createElement('div');
      label.className = 'prob-label';
      const dot = document.createElement('span');
      dot.className = 'chip-dot';
      dot.style.background = meta.colorVar;
      label.append(dot, document.createTextNode(item.label));

      const track = document.createElement('div');
      track.className = 'prob-track';
      const fill = document.createElement('div');
      fill.className = 'prob-fill';
      track.appendChild(fill);

      const val = document.createElement('span');
      val.className = 'prob-value';
      val.textContent = `${item.count} (${item.percent.toFixed(0)}%)`;

      row.append(label, track, val);
      el.batchDistribution.appendChild(row);
      requestAnimationFrame(() => {
        fill.style.width = `${item.percent}%`;
      });
    });

    el.batchTableBody.innerHTML = '';
    data.results.forEach((r, idx) => {
      const tr = document.createElement('tr');
      const tdIdx = document.createElement('td');
      tdIdx.className = 'cell-num muted-inline';
      tdIdx.textContent = String(idx + 1);

      const tdText = document.createElement('td');
      tdText.className = 'cell-text';
      tdText.textContent = r.text;

      const tdEmo = document.createElement('td');
      tdEmo.appendChild(createEmotionTag(r.predicted_emotion, r.predicted_label));

      const tdConf = document.createElement('td');
      tdConf.className = 'cell-num';
      tdConf.textContent = `${r.confidence.toFixed(1)}%`;

      const tdRunner = document.createElement('td');
      tdRunner.className = 'muted-inline';
      tdRunner.style.whiteSpace = 'nowrap';
      tdRunner.textContent = `${r.runner_up.label} (${r.runner_up.confidence.toFixed(1)}%)`;

      tr.append(tdIdx, tdText, tdEmo, tdConf, tdRunner);
      el.batchTableBody.appendChild(tr);
    });
  }

  function exportBatchCsv() {
    if (!lastBatchResponse) return;
    const esc = (v) => `"${String(v).replace(/"/g, '""')}"`;
    const header = ['Index', 'Text', 'Predicted Emotion', 'Confidence (%)', 'Runner-up', 'Runner-up (%)', 'OOV Tokens'];
    const rows = lastBatchResponse.results.map((r, i) => [
      i + 1,
      esc(r.text),
      esc(r.predicted_label),
      r.confidence.toFixed(2),
      esc(r.runner_up.label),
      r.runner_up.confidence.toFixed(2),
      r.token_analysis.oov_count,
    ]);
    const csv = [header.join(','), ...rows.map((r) => r.join(','))].join('\n');
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'emotion_predictions.csv';
    a.click();
    URL.revokeObjectURL(url);
  }

  async function checkHealth() {
    try {
      const resp = await fetch('/api/health');
      const data = await resp.json();
      if (data.model_loaded) {
        el.statusPill.className = 'status-pill is-ready';
        el.statusText.textContent = 'Model ready';
      } else {
        el.statusPill.className = 'status-pill is-error';
        el.statusText.textContent = 'Model error';
      }
    } catch {
      el.statusPill.className = 'status-pill is-error';
      el.statusText.textContent = 'Server offline';
    }
  }

  async function openModelDialog() {
    if (typeof el.modelDialog.showModal === 'function') {
      el.modelDialog.showModal();
    } else {
      el.modelDialog.setAttribute('open', '');
    }

    if (modelInfoCache) {
      renderModelInfo(modelInfoCache);
      return;
    }

    try {
      const resp = await fetch('/api/model-info');
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || 'Could not load model info.');
      modelInfoCache = data;
      renderModelInfo(data);
    } catch (err) {
      el.modelDialogBody.textContent = err.message || 'Failed to load model details.';
    }
  }

  function renderModelInfo(info) {
    el.modelDialogBody.innerHTML = '';

    const grid = document.createElement('div');
    grid.className = 'info-grid';
    const stats = [
      ['Parameters', info.total_params.toLocaleString()],
      ['Model Size', `${info.model_size_mb} MB`],
      ['Max Length', `${info.max_sequence_length} tokens (${info.padding})`],
      ['Effective Vocab', info.tokenizer.effective_vocab_size.toLocaleString()],
      ['Total Unique Tokens', info.tokenizer.total_vocab_size.toLocaleString()],
      ['Tokenizer Docs', info.tokenizer.document_count.toLocaleString()],
      ['Keras Version', info.keras_version || '—'],
      ['Saved Date', (info.date_saved || '—').replace('@', ' ')],
      ['Loss', info.compile_loss || '—'],
    ];
    stats.forEach(([k, v]) => {
      const box = document.createElement('div');
      box.className = 'info-stat';
      const label = document.createElement('span');
      label.textContent = k;
      const val = document.createElement('strong');
      val.textContent = v;
      box.append(label, val);
      grid.appendChild(box);
    });
    el.modelDialogBody.appendChild(grid);

    const table = document.createElement('table');
    table.className = 'layer-table';
    table.innerHTML = '<thead><tr><th>Layer</th><th>Name</th><th>Configuration</th></tr></thead>';
    const tbody = document.createElement('tbody');
    info.layers.forEach((layer) => {
      const tr = document.createElement('tr');
      const td1 = document.createElement('td');
      td1.textContent = layer.type;
      const td2 = document.createElement('td');
      const code = document.createElement('code');
      code.textContent = layer.name;
      td2.appendChild(code);
      const td3 = document.createElement('td');
      td3.textContent = layer.detail;
      tr.append(td1, td2, td3);
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    el.modelDialogBody.appendChild(table);

    const note = document.createElement('div');
    note.className = 'note-box';
    note.textContent = info.label_note;
    el.modelDialogBody.appendChild(note);
  }

  function switchTab(mode) {
    const isSingle = mode === 'single';
    el.tabSingle.classList.toggle('is-active', isSingle);
    el.tabSingle.setAttribute('aria-selected', String(isSingle));
    el.tabBatch.classList.toggle('is-active', !isSingle);
    el.tabBatch.setAttribute('aria-selected', String(!isSingle));
    el.panelSingle.hidden = !isSingle;
    el.panelBatch.hidden = isSingle;
  }

  // Events
  el.themeToggle.addEventListener('click', () => {
    const current = document.documentElement.getAttribute('data-theme');
    const next = current === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    try {
      localStorage.setItem(STORAGE_KEYS.theme, next);
    } catch {}
  });

  el.errorDismiss.addEventListener('click', clearError);
  el.tabSingle.addEventListener('click', () => switchTab('single'));
  el.tabBatch.addEventListener('click', () => switchTab('batch'));

  el.textInput.addEventListener('input', updateInputStats);
  el.textInput.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault();
      runSinglePrediction();
    }
  });

  el.singleForm.addEventListener('submit', (e) => {
    e.preventDefault();
    runSinglePrediction();
  });

  el.clearBtn.addEventListener('click', () => {
    el.textInput.value = '';
    updateInputStats();
    clearError();
    el.emptyState.hidden = false;
    el.resultStack.hidden = true;
    el.ambientGlow.style.setProperty('--glow-color', 'transparent');
    lastResult = null;
    el.textInput.focus();
  });

  el.sortToggleBtn.addEventListener('click', () => {
    probSort = probSort === 'desc' ? 'index' : 'desc';
    el.sortToggleBtn.textContent = probSort === 'desc' ? 'Sort: Highest first' : 'Sort: Index order (0–5)';
    if (lastResult) renderProbabilities(lastResult);
  });

  el.copyResultBtn.addEventListener('click', async () => {
    if (!lastResult) return;
    try {
      await navigator.clipboard.writeText(JSON.stringify(lastResult, null, 2));
      const orig = el.copyResultBtn.textContent;
      el.copyResultBtn.textContent = 'Copied!';
      setTimeout(() => { el.copyResultBtn.textContent = orig; }, 1400);
    } catch {
      showError('Clipboard permission denied.');
    }
  });

  el.clearHistoryBtn.addEventListener('click', () => {
    historyItems = [];
    saveHistory();
    renderHistory();
  });

  el.batchInput.addEventListener('input', updateBatchCount);
  el.loadSampleBatchBtn.addEventListener('click', () => {
    el.batchInput.value = SAMPLE_BATCH.join('\n');
    updateBatchCount();
  });
  el.clearBatchBtn.addEventListener('click', () => {
    el.batchInput.value = '';
    el.batchResults.hidden = true;
    lastBatchResponse = null;
    updateBatchCount();
  });
  el.runBatchBtn.addEventListener('click', runBatchPrediction);
  el.exportCsvBtn.addEventListener('click', exportBatchCsv);

  el.batchFileInput.addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const content = await file.text();
      const lines = content
        .split(/\r?\n/)
        .map((line) => {
          const trimmed = line.trim();
          if (!trimmed) return '';
          if (file.name.toLowerCase().endsWith('.csv')) {
            const match = trimmed.match(/^"((?:[^"]|"")*)"|^([^,]+)/);
            return match ? (match[1] !== undefined ? match[1].replace(/""/g, '"') : match[2]).trim() : trimmed;
          }
          return trimmed;
        })
        .filter(Boolean);
      el.batchInput.value = lines.slice(0, 100).join('\n');
      updateBatchCount();
    } catch {
      showError('Could not read the selected file.');
    } finally {
      el.batchFileInput.value = '';
    }
  });

  el.modelInfoBtn.addEventListener('click', openModelDialog);
  el.closeDialogBtn.addEventListener('click', () => el.modelDialog.close());
  el.modelDialog.addEventListener('click', (e) => {
    if (e.target === el.modelDialog) el.modelDialog.close();
  });

  // Init
  renderExamplesAndLegend();
  renderHistory();
  updateInputStats();
  updateBatchCount();
  checkHealth();
})();
