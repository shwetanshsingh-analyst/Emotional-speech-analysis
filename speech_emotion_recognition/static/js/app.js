/* ═══════════════════════════════════════════════════════
   SPEECH EMOTION RECOGNITION — FRONTEND JS
   Handles: file upload, drag-drop, microphone, waveform,
            live canvas, prediction display, history
═══════════════════════════════════════════════════════ */

'use strict';

// ─── Emotion Config ──────────────────────────────────────────────
const EMOTIONS = ['neutral','calm','happy','sad','angry','fearful','disgust','surprised'];
const EMOTION_COLORS = {
  neutral:   '#94A3B8',
  calm:      '#38BDF8',
  happy:     '#FACC15',
  sad:       '#818CF8',
  angry:     '#F87171',
  fearful:   '#A78BFA',
  disgust:   '#34D399',
  surprised: '#FB923C'
};
const EMOTION_EMOJIS = {
  neutral: '', calm: '', happy: '', sad: '',
  angry: '', fearful: '', disgust: '', surprised: ''
};

// ─── DOM References ──────────────────────────────────────────────
const dropZone       = document.getElementById('dropZone');
const fileInput      = document.getElementById('fileInput');
const fileInfo       = document.getElementById('fileInfo');
const fileName       = document.getElementById('fileName');
const fileMeta       = document.getElementById('fileMeta');
const clearFile      = document.getElementById('clearFile');
const analyzeBtn     = document.getElementById('analyzeBtn');
const waveformCanvas = document.getElementById('waveformCanvas');
const resultIdle     = document.getElementById('resultIdle');
const resultLoading  = document.getElementById('resultLoading');
const resultContent  = document.getElementById('resultContent');
const resultEmoji    = document.getElementById('resultEmoji');
const resultEmotion  = document.getElementById('resultEmotion');
const confidenceFill = document.getElementById('confidenceFill');
const confidenceVal  = document.getElementById('confidenceVal');
const probBars       = document.getElementById('probBars');
const audioStats     = document.getElementById('audioStats');
const emotionDisplay = document.getElementById('emotionDisplay');
const historyList    = document.getElementById('historyList');
const clearHistoryBtn= document.getElementById('clearHistory');
const modelBadge     = document.getElementById('modelBadge');
const modelStatus    = document.getElementById('modelStatus');
const modelInfoText  = document.getElementById('modelInfoText');
const recordBtn      = document.getElementById('recordBtn');
const recordText     = document.getElementById('recordText');
const recordTimer    = document.getElementById('recordTimer');
const timerDisplay   = document.getElementById('timerDisplay');
const liveCanvas     = document.getElementById('liveCanvas');
const liveResult     = document.getElementById('liveResult');
const liveEmotion    = document.getElementById('liveEmotion');
const liveConf       = document.getElementById('liveConf');

let selectedFile = null;
let analysisHistory = JSON.parse(localStorage.getItem('ser_history') || '[]');

// ─── Background Canvas ───────────────────────────────────────────
(function initBgCanvas() {
  const canvas = document.getElementById('bgCanvas');
  const ctx = canvas.getContext('2d');
  let w, h, particles = [];

  function resize() {
    w = canvas.width = window.innerWidth;
    h = canvas.height = window.innerHeight;
  }

  function createParticles() {
    particles = [];
    const count = Math.floor((w * h) / 18000);
    for (let i = 0; i < count; i++) {
      particles.push({
        x: Math.random() * w,
        y: Math.random() * h,
        r: Math.random() * 1.5 + 0.3,
        vx: (Math.random() - 0.5) * 0.25,
        vy: (Math.random() - 0.5) * 0.25,
        a: Math.random() * 0.5 + 0.1
      });
    }
  }

  function draw() {
    ctx.clearRect(0, 0, w, h);
    // Deep gradient
    const grad = ctx.createRadialGradient(w * 0.3, h * 0.2, 0, w * 0.3, h * 0.2, w * 0.7);
    grad.addColorStop(0, 'rgba(56,189,248,0.03)');
    grad.addColorStop(0.5, 'rgba(129,140,248,0.02)');
    grad.addColorStop(1, 'transparent');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    // Particles
    particles.forEach(p => {
      p.x += p.vx; p.y += p.vy;
      if (p.x < 0) p.x = w;
      if (p.x > w) p.x = 0;
      if (p.y < 0) p.y = h;
      if (p.y > h) p.y = 0;
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(56,189,248,${p.a})`;
      ctx.fill();
    });
    requestAnimationFrame(draw);
  }

  resize();
  createParticles();
  draw();
  window.addEventListener('resize', () => { resize(); createParticles(); });
})();

// ─── Emotion Chips ────────────────────────────────────────────────
(function initEmotionChips() {
  const container = document.getElementById('emotionChips');
  EMOTIONS.forEach(e => {
    const chip = document.createElement('div');
    chip.className = 'emotion-chip';
    chip.textContent = `${EMOTION_EMOJIS[e]} ${e}`;
    chip.style.borderColor = EMOTION_COLORS[e] + '66';
    chip.style.color = EMOTION_COLORS[e];
    container.appendChild(chip);
  });
})();

// ─── Model Info ───────────────────────────────────────────────────
async function loadModelInfo() {
  try {
    const res = await fetch('/api/model_info');
    const data = await res.json();
    const dot = document.querySelector('.badge-dot');
    if (data.loaded) {
      dot.classList.add('online');
      modelStatus.textContent = `Model Ready`;
      const meta = data.metadata;
      if (meta) {
        modelInfoText.textContent = `${meta.model_name.toUpperCase()} · Accuracy: ${(meta.test_accuracy*100).toFixed(1)}% · ${meta.num_classes} emotions`;
      } else {
        modelInfoText.textContent = 'Model loaded (no metadata)';
      }
    } else {
      modelStatus.textContent = 'Demo Mode';
      modelInfoText.textContent = 'No trained model found. Train a model first using train.py. Running in demo mode.';
    }
  } catch (e) {
    modelStatus.textContent = 'Server Error';
    modelInfoText.textContent = 'Could not connect to server.';
  }
}
loadModelInfo();

// ─── File Upload ──────────────────────────────────────────────────
function formatFileSize(bytes) {
  if (bytes < 1024) return bytes + ' B';
  if (bytes < 1048576) return (bytes / 1024).toFixed(1) + ' KB';
  return (bytes / 1048576).toFixed(1) + ' MB';
}

function setFile(file) {
  selectedFile = file;
  fileName.textContent = file.name;
  fileMeta.textContent = `${formatFileSize(file.size)} · ${file.type || 'audio'}`;
  fileInfo.classList.remove('hidden');
  analyzeBtn.disabled = false;
  drawWaveform(file);
}

function clearSelectedFile() {
  selectedFile = null;
  fileInput.value = '';
  fileInfo.classList.add('hidden');
  waveformCanvas.classList.add('hidden');
  analyzeBtn.disabled = true;
  showIdle();
}

fileInput.addEventListener('change', e => {
  if (e.target.files[0]) setFile(e.target.files[0]);
});

clearFile.addEventListener('click', clearSelectedFile);

// Drag & Drop
['dragenter','dragover'].forEach(ev => {
  dropZone.addEventListener(ev, e => {
    e.preventDefault();
    dropZone.classList.add('dragover');
  });
});
['dragleave','drop'].forEach(ev => {
  dropZone.addEventListener(ev, e => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
  });
});
dropZone.addEventListener('drop', e => {
  const file = e.dataTransfer.files[0];
  if (file) setFile(file);
});

// ─── Waveform Drawing ─────────────────────────────────────────────
async function drawWaveform(file) {
  try {
    const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const buffer = await file.arrayBuffer();
    const decoded = await audioCtx.decodeAudioData(buffer);
    const data = decoded.getChannelData(0);
    const canvas = waveformCanvas;
    canvas.classList.remove('hidden');
    const ctx = canvas.getContext('2d');
    const W = canvas.width = canvas.offsetWidth * window.devicePixelRatio;
    const H = canvas.height = 80 * window.devicePixelRatio;
    ctx.clearRect(0, 0, W, H);

    const step = Math.ceil(data.length / (W / 2));
    const amp = H / 2;

    ctx.beginPath();
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 1.5;
    ctx.moveTo(0, amp);

    for (let i = 0; i < W; i++) {
      let min = 1, max = -1;
      for (let j = 0; j < step; j++) {
        const val = data[(i * step + j)] || 0;
        if (val < min) min = val;
        if (val > max) max = val;
      }
      ctx.moveTo(i, amp + min * amp * 0.85);
      ctx.lineTo(i, amp + max * amp * 0.85);
    }
    ctx.stroke();
    audioCtx.close();
  } catch (e) {
    console.warn('Waveform drawing failed:', e);
  }
}

// ─── Result Display ───────────────────────────────────────────────
function showIdle() {
  resultIdle.classList.remove('hidden');
  resultLoading.classList.add('hidden');
  resultContent.classList.add('hidden');
}
function showLoading() {
  resultIdle.classList.add('hidden');
  resultLoading.classList.remove('hidden');
  resultContent.classList.add('hidden');
}
function showResult(data) {
  resultIdle.classList.add('hidden');
  resultLoading.classList.add('hidden');
  resultContent.classList.remove('hidden');

  const emotion = data.emotion;
  const color = EMOTION_COLORS[emotion] || '#38bdf8';
  const conf = Math.round(data.confidence * 100);

  // Animate emotion display
  resultEmoji.textContent = EMOTION_EMOJIS[emotion] || '🎙';
  resultEmotion.textContent = emotion.toUpperCase();
  resultEmotion.style.color = color;
  emotionDisplay.style.borderColor = color + '55';
  emotionDisplay.style.boxShadow = `0 0 30px ${color}22`;

  // Confidence bar
  setTimeout(() => {
    confidenceFill.style.width = conf + '%';
    confidenceFill.style.background = color;
    confidenceVal.textContent = conf + '%';
  }, 100);

  // Probability bars
  probBars.innerHTML = '';
  const sorted = Object.entries(data.probabilities).sort((a, b) => b[1] - a[1]);
  sorted.forEach(([emo, prob]) => {
    const pct = Math.round(prob * 100);
    const row = document.createElement('div');
    row.className = 'prob-row';
    row.innerHTML = `
      <span class="prob-label">${emo}</span>
      <div class="prob-track">
        <div class="prob-fill" style="width:0%;background:${EMOTION_COLORS[emo]};" data-pct="${pct}"></div>
      </div>
      <span class="prob-pct">${pct}%</span>
    `;
    probBars.appendChild(row);
  });
  setTimeout(() => {
    document.querySelectorAll('.prob-fill').forEach(el => {
      el.style.width = el.dataset.pct + '%';
    });
  }, 150);

  // Audio stats
  audioStats.innerHTML = '';
  if (data.duration) {
    audioStats.innerHTML += statPill('Duration', data.duration + 's');
  }
  if (data.sample_rate) {
    audioStats.innerHTML += statPill('Sample Rate', data.sample_rate + ' Hz');
  }
  if (data.demo_mode) {
    audioStats.innerHTML += statPill('Mode', 'DEMO');
  }
}

function statPill(label, val) {
  return `<div class="stat-pill"><div class="stat-label">${label}</div><div class="stat-val">${val}</div></div>`;
}

// ─── Analyze Button ───────────────────────────────────────────────
analyzeBtn.addEventListener('click', async () => {
  if (!selectedFile) return;

  showLoading();
  analyzeBtn.disabled = true;

  const formData = new FormData();
  formData.append('audio', selectedFile);

  try {
    const res = await fetch('/api/predict', { method: 'POST', body: formData });
    const data = await res.json();

    if (data.error) {
      showIdle();
      alert('Error: ' + data.error);
    } else {
      showResult(data);
      addToHistory(data, selectedFile.name);
    }
  } catch (e) {
    showIdle();
    alert('Network error. Is the Flask server running?');
  } finally {
    analyzeBtn.disabled = false;
  }
});

// ─── History ─────────────────────────────────────────────────────
function addToHistory(data, name) {
  const item = {
    emotion: data.emotion,
    confidence: Math.round(data.confidence * 100),
    file: name,
    time: new Date().toLocaleTimeString()
  };
  analysisHistory.unshift(item);
  if (analysisHistory.length > 20) analysisHistory.pop();
  localStorage.setItem('ser_history', JSON.stringify(analysisHistory));
  renderHistory();
}

function renderHistory() {
  if (analysisHistory.length === 0) {
    historyList.innerHTML = '<p class="empty-state">No analyses yet. Upload a file to begin.</p>';
    return;
  }
  historyList.innerHTML = analysisHistory.map(item => `
    <div class="history-item">
      <span class="hist-emotion-dot" style="background:${EMOTION_COLORS[item.emotion]};"></span>
      <span class="hist-emotion">${item.emotion}</span>
      <span class="hist-conf">${item.confidence}%</span>
      <span class="hist-file">${item.file}</span>
      <span class="hist-time">${item.time}</span>
    </div>
  `).join('');
}

clearHistoryBtn.addEventListener('click', () => {
  analysisHistory = [];
  localStorage.removeItem('ser_history');
  renderHistory();
});

renderHistory();

// ─── Live Microphone ─────────────────────────────────────────────
let mediaRecorder = null;
let audioChunks = [];
let recordingInterval = null;
let recordSeconds = 0;
let liveCtx = null;
let analyserNode = null;
let liveAnimId = null;

function formatTime(s) {
  const m = Math.floor(s / 60).toString().padStart(2,'0');
  const sec = (s % 60).toString().padStart(2,'0');
  return `${m}:${sec}`;
}

function drawLiveWaveform() {
  if (!analyserNode) return;
  const canvas = liveCanvas;
  const ctx = liveCtx;
  const W = canvas.width;
  const H = canvas.height;
  const bufferLength = analyserNode.frequencyBinCount;
  const dataArray = new Uint8Array(bufferLength);

  function animate() {
    liveAnimId = requestAnimationFrame(animate);
    analyserNode.getByteTimeDomainData(dataArray);

    ctx.fillStyle = '#111e33';
    ctx.fillRect(0, 0, W, H);

    ctx.beginPath();
    ctx.strokeStyle = '#f87171';
    ctx.lineWidth = 2;

    const sliceWidth = W / bufferLength;
    let x = 0;
    for (let i = 0; i < bufferLength; i++) {
      const v = dataArray[i] / 128.0;
      const y = v * H / 2;
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
      x += sliceWidth;
    }
    ctx.stroke();
  }
  animate();
}

function stopLiveAnimation() {
  if (liveAnimId) {
    cancelAnimationFrame(liveAnimId);
    liveAnimId = null;
  }
  // Clear canvas
  const ctx = liveCtx;
  if (ctx) {
    ctx.fillStyle = '#111e33';
    ctx.fillRect(0, 0, liveCanvas.width, liveCanvas.height);
  }
}

recordBtn.addEventListener('click', async () => {
  if (mediaRecorder && mediaRecorder.state === 'recording') {
    // Stop recording
    mediaRecorder.stop();
    clearInterval(recordingInterval);
    recordBtn.classList.remove('recording');
    recordText.textContent = 'Start Recording';
    recordTimer.classList.add('hidden');
    stopLiveAnimation();
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const source = audioCtx.createMediaStreamSource(stream);
    analyserNode = audioCtx.createAnalyser();
    analyserNode.fftSize = 2048;
    source.connect(analyserNode);

    // Setup canvas
    liveCanvas.width = liveCanvas.offsetWidth * window.devicePixelRatio;
    liveCanvas.height = 100 * window.devicePixelRatio;
    liveCtx = liveCanvas.getContext('2d');
    drawLiveWaveform();

    // Media recorder
    audioChunks = [];
    mediaRecorder = new MediaRecorder(stream);
    mediaRecorder.ondataavailable = e => audioChunks.push(e.data);

    mediaRecorder.onstop = async () => {
      stream.getTracks().forEach(t => t.stop());
      audioCtx.close();

      if (audioChunks.length === 0) return;

      const blob = new Blob(audioChunks, { type: 'audio/wav' });
      const formData = new FormData();
      formData.append('audio', blob, 'recording.wav');

      try {
        const res = await fetch('/api/predict_blob', { method: 'POST', body: formData });
        const data = await res.json();

        if (!data.error) {
          const color = EMOTION_COLORS[data.emotion] || '#38bdf8';
          liveEmotion.textContent = `${EMOTION_EMOJIS[data.emotion]} ${data.emotion.toUpperCase()}`;
          liveEmotion.style.color = color;
          liveConf.textContent = `Confidence: ${Math.round(data.confidence * 100)}%`;
          liveResult.classList.remove('hidden');
          addToHistory(data, 'live-recording.wav');
        }
      } catch (e) {
        console.error('Live prediction failed:', e);
      }
    };

    mediaRecorder.start();
    recordBtn.classList.add('recording');
    recordText.textContent = 'Stop Recording';
    recordTimer.classList.remove('hidden');
    recordSeconds = 0;
    timerDisplay.textContent = formatTime(0);

    recordingInterval = setInterval(() => {
      recordSeconds++;
      timerDisplay.textContent = formatTime(recordSeconds);
      // Auto-stop at 10 seconds
      if (recordSeconds >= 10) {
        recordBtn.click();
      }
    }, 1000);

  } catch (e) {
    alert('Microphone access denied or not available.');
  }
});
