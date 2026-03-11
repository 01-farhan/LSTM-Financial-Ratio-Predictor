// ═══════════════════════════════════════════════════
//  WORLD CITY LIGHTS CANVAS
// ═══════════════════════════════════════════════════
(function () {
  const canvas = document.getElementById('world-canvas');
  const ctx = canvas.getContext('2d');
  let W, H, stars = [], nodes = [];

  function resize() {
    W = canvas.width = window.innerWidth;
    H = canvas.height = window.innerHeight;
    init();
  }

  function init() {
    stars = Array.from({ length: 200 }, () => ({
      x: Math.random() * W, y: Math.random() * H,
      r: Math.random() * 1.2,
      a: Math.random(),
      da: (Math.random() - 0.5) * 0.005
    }));

    nodes = Array.from({ length: 80 }, () => ({
      x: Math.random() * W, y: Math.random() * H,
      vx: (Math.random() - 0.5) * 0.3,
      vy: (Math.random() - 0.5) * 0.3,
      r: Math.random() * 2 + 0.8,
      color: ['#38bdf8', '#818cf8', '#4ade80', '#fb923c'][Math.floor(Math.random() * 4)],
      pulse: Math.random() * Math.PI * 2,
    }));
  }

  function draw() {
    ctx.clearRect(0, 0, W, H);

    const grad = ctx.createRadialGradient(W / 2, H / 2, 0, W / 2, H / 2, Math.max(W, H));
    grad.addColorStop(0, 'rgba(4,12,30,0.95)');
    grad.addColorStop(1, 'rgba(2,5,15,0.98)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, W, H);

    stars.forEach(s => {
      s.a += s.da;
      if (s.a < 0 || s.a > 1) s.da *= -1;
      ctx.beginPath();
      ctx.arc(s.x, s.y, s.r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(200,220,255,${s.a * 0.6})`;
      ctx.fill();
    });

    nodes.forEach((a, i) => {
      nodes.slice(i + 1).forEach(b => {
        const d = Math.hypot(a.x - b.x, a.y - b.y);
        if (d < 160) {
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(b.x, b.y);
          ctx.strokeStyle = `rgba(56,189,248,${(1 - d / 160) * 0.15})`;
          ctx.lineWidth = 0.5;
          ctx.stroke();
        }
      });
    });

    nodes.forEach(n => {
      n.x += n.vx; n.y += n.vy;
      n.pulse += 0.03;
      if (n.x < 0 || n.x > W) n.vx *= -1;
      if (n.y < 0 || n.y > H) n.vy *= -1;

      const pf = 0.7 + 0.3 * Math.sin(n.pulse);
      const grd = ctx.createRadialGradient(n.x, n.y, 0, n.x, n.y, n.r * 8);
      grd.addColorStop(0, n.color.replace(')', `,${0.9 * pf})`).replace('rgb', 'rgba'));
      grd.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.beginPath();
      ctx.arc(n.x, n.y, n.r * 8, 0, Math.PI * 2);
      ctx.fillStyle = grd;
      ctx.fill();

      ctx.beginPath();
      ctx.arc(n.x, n.y, n.r * pf, 0, Math.PI * 2);
      ctx.fillStyle = n.color;
      ctx.shadowColor = n.color;
      ctx.shadowBlur = 10;
      ctx.fill();
      ctx.shadowBlur = 0;
    });

    requestAnimationFrame(draw);
  }

  window.addEventListener('resize', resize);
  resize();
  draw();
})();


// ═══════════════════════════════════════════════════
//  FILE HANDLING
// ═══════════════════════════════════════════════════
let selectedFiles = [];

const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const fileChips = document.getElementById('fileChips');

dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('drag-over'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  addFiles([...e.dataTransfer.files]);
});
fileInput.addEventListener('change', () => addFiles([...fileInput.files]));

function addFiles(files) {
  files.forEach(f => {
    if (f.name.endsWith('.csv') && !selectedFiles.find(x => x.name === f.name))
      selectedFiles.push(f);
  });
  renderChips();
}

function renderChips() {
  fileChips.innerHTML = '';
  selectedFiles.forEach((f, i) => {
    const chip = document.createElement('div');
    chip.className = 'chip';
    chip.innerHTML = `📄 ${f.name} <span class="remove" onclick="removeFile(${i})">✕</span>`;
    fileChips.appendChild(chip);
  });
}

function removeFile(i) {
  selectedFiles.splice(i, 1);
  renderChips();
}


// ═══════════════════════════════════════════════════
//  PREDICTION
// ═══════════════════════════════════════════════════
let allResults = [];
let activeIdx = 0;

const loaderMsgs = [
  'LOADING DATA...', 'SCALING FEATURES...', 'BUILDING LSTM...',
  'TRAINING MODEL...', 'RUNNING MONTE CARLO...', 'GENERATING CHARTS...'
];

async function runPrediction() {
  if (!selectedFiles.length) {
    alert('Please upload at least one CSV file.');
    return;
  }

  const btn = document.getElementById('runBtn');
  const loader = document.getElementById('loader');
  const loaderText = document.getElementById('loaderText');

  btn.disabled = true;
  loader.classList.add('active');
  document.getElementById('results').style.display = 'none';

  let msgIdx = 0;
  const msgTimer = setInterval(() => {
    loaderText.textContent = loaderMsgs[msgIdx++ % loaderMsgs.length];
  }, 2200);

  const fd = new FormData();
  selectedFiles.forEach(f => fd.append('files', f));
  fd.append('look_back', document.getElementById('lookBack').value);
  fd.append('epochs', document.getElementById('epochs').value);
  fd.append('next_label', document.getElementById('nextLabel').value);
  fd.append('ci_pct', document.getElementById('ciPct').value);

  try {
    const res = await fetch('/predict', { method: 'POST', body: fd });
    const data = await res.json();
    clearInterval(msgTimer);
    loader.classList.remove('active');
    btn.disabled = false;

    if (data.error) { showError(data.error); return; }

    allResults = data.results;
    activeIdx = 0;
    renderResults();
  } catch (e) {
    clearInterval(msgTimer);
    loader.classList.remove('active');
    btn.disabled = false;
    showError('Server error: ' + e.message);
  }
}


// ═══════════════════════════════════════════════════
//  RENDER RESULTS
// ═══════════════════════════════════════════════════
function renderResults() {
  document.getElementById('results').style.display = 'block';

  const compSection = document.getElementById('comparisonSection');
  const compGrid = document.getElementById('comparisonGrid');

  if (allResults.length > 1) {
    compSection.style.display = 'block';
    compGrid.innerHTML = allResults.map((r, i) => {
      if (r.error) return `<div class="company-card"><div class="company-name">${r.company}</div><div class="error-box">${r.error}</div></div>`;
      const mape = r.metrics?.mape;
      const cls = mapeClass(mape);
      return `<div class="company-card ${i === activeIdx ? 'active' : ''}" onclick="switchCompany(${i})">
        <div class="company-name">${r.company.toUpperCase()}</div>
        <div class="mini-metrics">
          <span>Years: ${r.n_years}</span>
          <span>Ratios: ${r.n_ratios}</span>
          <span class="${cls}">MAPE: ${mape?.toFixed(2) || 'N/A'}%</span>
        </div>
      </div>`;
    }).join('');
  } else {
    compSection.style.display = 'none';
  }

  const tabs = document.getElementById('companyTabs');
  tabs.innerHTML = allResults.map((r, i) =>
    `<button class="tab-btn ${i === activeIdx ? 'active' : ''}" onclick="switchCompany(${i})">${r.company}</button>`
  ).join('');

  renderTabContent(activeIdx);
}

function switchCompany(i) {
  activeIdx = i;
  document.querySelectorAll('.tab-btn').forEach((b, j) => b.classList.toggle('active', j === i));
  document.querySelectorAll('.company-card').forEach((c, j) => c.classList.toggle('active', j === i));
  renderTabContent(i);
}

function renderTabContent(i) {
  const r = allResults[i];
  const content = document.getElementById('tabContent');

  if (r.error) {
    content.innerHTML = `<div class="error-box">❌ ${r.error}</div>`;
    return;
  }

  const m = r.metrics || {};
  const mape = m.mape;
  const mapeC = mapeClass(mape);
  const mapeLbl = mape < 15 ? '✅ Excellent' : mape < 30 ? '🟡 Acceptable' : '🔴 Needs more data';

  const csvRows = ['Ratio,Predicted,Lower CI,Upper CI',
    ...r.predictions.map(p => `${p.ratio},${p.predicted},${p.lower},${p.upper}`)
  ].join('\n');
  const csvBlob = new Blob([csvRows], { type: 'text/csv' });
  const csvUrl = URL.createObjectURL(csvBlob);

  content.innerHTML = `
    <div class="metrics-row">
      <div class="metric-box">
        <div class="metric-label">Test MSE</div>
        <div class="metric-val ok">${m.mse?.toFixed(6) ?? 'N/A'}</div>
        <div class="metric-badge">Mean Squared Error</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">Test RMSE</div>
        <div class="metric-val ok">${m.rmse?.toFixed(4) ?? 'N/A'}</div>
        <div class="metric-badge">Root Mean Sq. Error</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">Test MAPE</div>
        <div class="metric-val ${mapeC}">${mape?.toFixed(2) ?? 'N/A'}%</div>
        <div class="metric-badge">${mapeLbl}</div>
      </div>
    </div>

    <div class="card-title" style="margin-bottom:1rem">
      Predicted Ratios — ${r.next_label} &nbsp;
      <a class="dl-btn" href="${csvUrl}" download="${r.company}_forecast.csv">⬇ Download CSV</a>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Ratio</th>
            <th>Predicted Value</th>
            <th>${r.ci_pct}% Confidence Interval</th>
          </tr>
        </thead>
        <tbody>
          ${r.predictions.map(p => `
            <tr>
              <td>${p.ratio}</td>
              <td><span class="pred-val">${fmt(p.predicted, p.ratio)}</span></td>
              <td class="ci-range">${fmt(p.lower, p.ratio)} — ${fmt(p.upper, p.ratio)}</td>
            </tr>`).join('')}
        </tbody>
      </table>
    </div>

    <div class="card-title" style="margin-bottom:1rem">Charts</div>
    <div class="chart-toggle-row">
      <button class="chart-toggle active" onclick="showChart('actual',this)">Actual vs Predicted</button>
      <button class="chart-toggle" onclick="showChart('forecast',this)">Forecast + CI</button>
    </div>
    <div class="chart-section">
      <img id="chart-actual"   class="chart-img visible" src="data:image/png;base64,${r.charts.actual_vs_pred}" alt="Actual vs Predicted">
      <img id="chart-forecast" class="chart-img"         src="data:image/png;base64,${r.charts.forecast}"       alt="Forecast">
    </div>
  `;
}

function showChart(type, btn) {
  document.querySelectorAll('.chart-toggle').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById('chart-actual').classList.toggle('visible', type === 'actual');
  document.getElementById('chart-forecast').classList.toggle('visible', type === 'forecast');
}

function fmt(val, ratio) {
  if (val === null || val === undefined) return 'N/A';
  const r = ratio.toLowerCase();
  if (r.includes('%')) return (val * (Math.abs(val) < 2 ? 100 : 1)).toFixed(2) + '%';
  if (r.includes('eps') || r.includes('inr')) return '₹' + val.toFixed(2);
  if (r.includes('p/e') || r.includes('p/b') || r.includes('ev/')) return val.toFixed(1) + 'x';
  return val.toFixed(4);
}

function mapeClass(mape) {
  if (!mape) return '';
  return mape < 15 ? 'good' : mape < 30 ? 'ok' : 'bad';
}

function showError(msg) {
  document.getElementById('results').style.display = 'block';
  document.getElementById('tabContent').innerHTML = `<div class="error-box">❌ ${msg}</div>`;
  document.getElementById('companyTabs').innerHTML = '';
  document.getElementById('comparisonSection').style.display = 'none';
}
