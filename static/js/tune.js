let sessionId = null;
  let currentSummary = null;
  let previousSummary = null;
  let lastUserName = null;
  let isSubmitting = false;

  const introPanel = document.getElementById('intro-panel');
  const testPanel = document.getElementById('test-panel');
  const resultsPanel = document.getElementById('results-panel');

  const stageBadge = document.getElementById('stage-badge');
  const trialCounter = document.getElementById('trial-counter');
  const progressBar = document.getElementById('progress-bar');

  // Start Calibration
  async function startCalibration(userName) {
    try {
      const res = await fetch('/api/tune/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ user_name: userName })
      });
      const data = await res.json();
      if (data.error) throw new Error(data.error);

      sessionId = data.session_id;
      lastUserName = userName;
      introPanel.style.display = 'none';
      resultsPanel.style.display = 'none';
      testPanel.style.display = 'block';

      renderTrial(data.trial);
    } catch (err) {
      alert('Failed to start calibration: ' + err.message);
    }
  }

  document.getElementById('start-btn').addEventListener('click', () => {
    startCalibration(document.getElementById('user-name').value.trim() || 'My Vision');
  });

  document.getElementById('retest-btn').addEventListener('click', () => {
    previousSummary = currentSummary;
    startCalibration(lastUserName || 'My Vision');
  });

  // Render a trial
  function renderTrial(trial) {
    if (!trial) return;
    const pct = Math.min(99, Math.round((trial.progress || 0) * 100));
    stageBadge.textContent = `Calibrating — ${pct}%`;
    trialCounter.textContent = `Trial #${trial.trial_id}`;
    progressBar.style.width = pct + '%';

    trial.cards.forEach((c, idx) => {
      document.getElementById(`swatch-${idx}`).style.backgroundColor = c.hex;
    });
  }

  // Answer submission
  async function submitCardChoice(idx) {
    if (!sessionId || isSubmitting) return;
    isSubmitting = true;

    try {
      const res = await fetch('/api/tune/answer', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: sessionId, chosen_index: idx })
      });
      const data = await res.json();
      if (data.error) throw new Error(data.error);

      const fb = data.feedback;
      if (fb.is_correct) {
        showToast('Correct', 'correct');
      } else if (idx === -1) {
        showToast(`Card ${fb.correct_index + 1} was the target — stepping contrast up`, 'incorrect');
      } else {
        showToast(`Card ${fb.correct_index + 1} was the target`, 'incorrect');
      }

      if (data.is_complete) {
        renderResults(data.summary);
      } else {
        renderTrial(data.next_trial);
      }
    } catch (err) {
      showToast('Error: ' + err.message, 'incorrect');
    } finally {
      isSubmitting = false;
    }
  }

  // Card click handlers
  document.querySelectorAll('.stimulus-card').forEach(card => {
    card.addEventListener('click', () => {
      submitCardChoice(parseInt(card.dataset.idx));
    });
  });

  // Can't tell button handler
  document.getElementById('cant-tell-btn').addEventListener('click', () => {
    submitCardChoice(-1);
  });

  // Keyboard shortcut handlers (1, 2, 3, 0, Space, C)
  window.addEventListener('keydown', e => {
    if (testPanel.style.display !== 'none') {
      if (e.key === '1') submitCardChoice(0);
      else if (e.key === '2') submitCardChoice(1);
      else if (e.key === '3') submitCardChoice(2);
      else if (e.key === '0' || e.key === ' ' || e.key.toLowerCase() === 'c') {
        e.preventDefault();
        submitCardChoice(-1);
      }
    }
  });

  // Render Results
  function renderResults(summary) {
    currentSummary = summary;
    testPanel.style.display = 'none';
    resultsPanel.style.display = 'block';

    document.getElementById('result-diagnosis').textContent = summary.display_deficiency;
    document.getElementById('result-notes').textContent = summary.notes;
    document.getElementById('save-profile-name').value = summary.user_name.toLowerCase().replace(/\s+/g, '_');

    const tbody = document.getElementById('threshold-tbody');
    tbody.replaceChildren();
    for (const [ax, th] of Object.entries(summary.thresholds)) {
      const sev = summary.severities_by_axis[ax];
      const tr = document.createElement('tr');
      const cells = [`${ax} Axis`, th.toFixed(4), `${Math.round(sev * 100)}%`];
      cells.forEach((text, i) => {
        const td = document.createElement('td');
        td.textContent = text;
        if (i === 0) td.style.cssText = 'font-weight: 500; text-transform: capitalize;';
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    }

    const compare = document.getElementById('retest-compare');
    if (previousSummary) {
      const parts = Object.entries(summary.thresholds).map(([ax, th]) => {
        const prev = previousSummary.thresholds[ax];
        return prev === undefined ? null : `${ax} ${prev.toFixed(4)} → ${th.toFixed(4)}`;
      }).filter(Boolean);
      compare.textContent = `Previous run: ${previousSummary.display_deficiency}. Thresholds ${parts.join(', ')}. ` +
        (previousSummary.primary_deficiency === summary.primary_deficiency
          ? 'Same result both times.'
          : 'The result changed between runs, so treat it as uncertain.');
      compare.style.display = 'block';
    } else {
      compare.style.display = 'none';
    }

    const p = summary.simulation;
    const fmt = mat => mat.map(row => '  [ ' + row.map(v => v.toFixed(4).padStart(7)).join(', ') + ' ]').join('\n');
    let modelText;
    if (p.type === 'normal' || p.severity === 0) {
      modelText = '  identity (no simulation)';
    } else if (JSON.stringify(p.h1) === JSON.stringify(p.h2)) {
      modelText = fmt(p.h1) + (p.mix < 1 ? `\n  blended ${Math.round(p.mix * 100)}% with the original` : '');
    } else {
      modelText = 'Brettel 1997 half-plane A:\n' + fmt(p.h1) + '\nhalf-plane B:\n' + fmt(p.h2) +
        `\n  blended ${Math.round(p.mix * 100)}% with the original`;
    }
    document.getElementById('matrix-code').textContent = modelText;
  }

  // Save Profile
  document.getElementById('save-btn').addEventListener('click', async () => {
    if (!currentSummary) return;
    const nameInput = document.getElementById('save-profile-name').value.trim();
    if (!nameInput) {
      alert('Please enter a profile name.');
      return;
    }

    const payload = { ...currentSummary, profile_name: nameInput };

    try {
      let res = await fetch('/api/profiles/save', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      let data = await res.json();
      if (res.status === 409 && data.exists) {
        if (!confirm(`A profile named "${nameInput}" already exists. Replace it?`)) return;
        res = await fetch('/api/profiles/save', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ ...payload, overwrite: true })
        });
        data = await res.json();
      }
      if (data.error) throw new Error(data.error);

      window.location.href = `/?profile=${encodeURIComponent(data.profile.profile_name)}`;
    } catch (err) {
      alert('Failed to save profile: ' + err.message);
    }
  });

  function showToast(msg, type = '') {
    const t = document.getElementById('toast');
    t.textContent = msg;
    t.className = type;
    t.style.display = 'block';
    setTimeout(() => { t.style.display = 'none'; }, 1200);
  }
