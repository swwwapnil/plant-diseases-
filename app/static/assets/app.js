/* ---------- Global Config ---------- */
const API_BASE = window.location.origin;
const PREDICT_URL = `${API_BASE}/api/predict`;

/* ---------- Navbar Active State ---------- */
function setActiveNav() {
  const path = window.location.pathname.replace(/\/+$/,'') || '/';
  document.querySelectorAll('a[data-nav]').forEach(a=>{
    const href = a.getAttribute('href');
    if ((href === '/' && path === '/') || (href !== '/' && path.startsWith(href))) {
      a.classList.add('active');
    }
  });
}
document.addEventListener('DOMContentLoaded', setActiveNav);

/* ---------- Utils ---------- */
function humanSize(bytes){const u=['B','KB','MB','GB'];let i=0,n=bytes;while(n>1024&&i<u.length-1){n/=1024;i++}return n.toFixed(1)+' '+u[i]}
function fmtDate(d){const dt=new Date(d);return dt.toLocaleString()}
function toDataURL(file){return new Promise((res,rej)=>{const r=new FileReader();r.onload=()=>res(r.result);r.onerror=rej;r.readAsDataURL(file);});}

/* ---------- Local History (no DB yet) ---------- */
const STORAGE_KEY = 'pdd_history_v1';
function loadHistory(){ try{ return JSON.parse(localStorage.getItem(STORAGE_KEY)||'[]'); }catch{ return [] } }
function saveHistory(items){ localStorage.setItem(STORAGE_KEY, JSON.stringify(items)); }
function addHistory(entry){ const items=loadHistory(); items.unshift(entry); saveHistory(items); }
function clearHistory(){ localStorage.removeItem(STORAGE_KEY); }

/* ---------- Export CSV (client-side) ---------- */
function exportCSV(){
  const rows = loadHistory().map(h => [h.when, h.crop || '-', h.label, h.confidence, h.filename]);
  rows.unshift(['DateTime','Crop','Label','Confidence','File']);
  const csv = rows.map(r => r.map(x => `"${String(x).replace(/"/g,'""')}"`).join(',')).join('\n');
  const blob = new Blob([csv],{type:'text/csv'}); const a=document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = 'predictions.csv'; a.click();
}

/* ---------- Predict Page Hook ---------- */
async function initPredictPage(){
  const drop = document.getElementById('drop');
  const fileInput = document.getElementById('fileInput');
  const pickBtn = document.getElementById('pickBtn');
  const predictBtn = document.getElementById('predictBtn');
  const clearBtn = document.getElementById('clearBtn');
  const previewWrap = document.getElementById('previewWrap');
  const preview = document.getElementById('preview');
  const meta = document.getElementById('meta');
  const statusEl = document.getElementById('status');
  const cropInfo = document.getElementById('cropInfo');          // 🆕
  const predLabelEl = document.getElementById('predLabel');
  const bar = document.getElementById('bar');
  const confText = document.getElementById('confText');
  const remediesEl = document.getElementById('remedies');

  let currentFile = null;

  function resetUI(){
    currentFile=null;
    fileInput.value='';
    previewWrap.style.display='none';
    preview.src='';
    meta.textContent='';
    predictBtn.disabled=true;
    clearBtn.disabled=true;
    statusEl.textContent='No prediction yet.';
    cropInfo && (cropInfo.textContent='');                      // 🆕
    predLabelEl.textContent='';
    bar.style.width='0%';
    confText.textContent='';
    remediesEl.textContent='Upload an image to see tailored tips.';
  }

  function setBusy(b){
    predictBtn.disabled=b||!currentFile;
    pickBtn.disabled=b;
    clearBtn.disabled=b;
    statusEl.textContent=b?'Analyzing image…':'Ready';
  }

  function handleFiles(files){
    if(!files||!files[0])return;
    const f=files[0];
    const ok = ['image/jpeg','image/png','image/webp'];
    if(!ok.includes(f.type)){ statusEl.innerHTML='<span class="badge">Please select a JPG/PNG/WEBP.</span>'; return; }
    if(f.size>10*1024*1024){ statusEl.innerHTML='<span class="badge">Max 10MB</span>'; return; }
    currentFile=f;
    clearBtn.disabled=false; predictBtn.disabled=false;
    const url=URL.createObjectURL(f); preview.src=url; previewWrap.style.display='block';
    meta.textContent=`${f.name} · ${humanSize(f.size)}`;
    statusEl.textContent='Ready to predict';
  }

  pickBtn?.addEventListener('click',()=>fileInput.click());
  fileInput?.addEventListener('change',e=>handleFiles(e.target.files));
  ['dragenter','dragover'].forEach(evt=>drop?.addEventListener(evt,e=>{e.preventDefault();drop.classList.add('dragover');}));
  ['dragleave','drop'].forEach(evt=>drop?.addEventListener(evt,e=>{e.preventDefault();drop.classList.remove('dragover');}));
  drop?.addEventListener('drop',e=>handleFiles(e.dataTransfer.files));

  predictBtn?.addEventListener('click', async ()=>{
    if(!currentFile)return; setBusy(true);
    try{
      const fd=new FormData(); fd.append('file', currentFile);
      const res=await fetch(PREDICT_URL,{method:'POST',body:fd});
      const data=await res.json();
      if(!res.ok) throw new Error(data?.error||'Prediction failed');

      // 🆕 Show crop info if available (from two-stage API)
      const crop = data.crop || (data.stage === 'crop' ? '—' : undefined);
      if (cropInfo) {
        if (crop) {
          const cconf = (typeof data.crop_confidence === 'number')
            ? ` (${(data.crop_confidence*100).toFixed(1)}%)` : '';
          cropInfo.textContent = `Crop: ${crop}${cconf}`;
        } else {
          cropInfo.textContent = '';
        }
      }

      // Disease label + confidence (or “uncertain” cases)
      const label = data.predicted_label || 'Unknown';
      const conf  = (typeof data.confidence === 'number') ? data.confidence : 0;
      predLabelEl.textContent = `Prediction: ${label}`;
      bar.style.width = Math.round(conf*100)+'%';
      confText.textContent = `Confidence: ${(conf*100).toFixed(1)}%`;
      statusEl.textContent = 'Done';

      // Save to history (thumbnail as DataURL)
      const thumb = await toDataURL(currentFile);
      addHistory({
        when: new Date().toISOString(),
        crop: crop || '',
        label,
        confidence: (conf*100).toFixed(1)+'%',
        filename: currentFile.name,
        thumb
      });

      // Remedies text (fallback if API provided none)
      remediesEl.textContent = (data?.disease?.remedies)
        ? data.disease.remedies
        : '— Maintain hygiene, remove infected leaves, improve airflow, avoid overhead watering.';
    }catch(err){
      statusEl.innerHTML = `<span class="badge">${err.message}</span>`;
      if (cropInfo) cropInfo.textContent='';
      predLabelEl.textContent='';
      bar.style.width='0%';
      confText.textContent='';
    }finally{
      setBusy(false);
    }
  });

  clearBtn?.addEventListener('click', resetUI);
}

/* ---------- History Page Hook ---------- */
function initHistoryPage(){
  const tbody = document.getElementById('histRows');
  const empty = document.getElementById('empty');
  const btnClear = document.getElementById('btnClear');
  const btnExport = document.getElementById('btnExport');
  const data = loadHistory();

  if(!data.length){
    empty.style.display='block';
    btnClear && (btnClear.disabled=true);
    btnExport && (btnExport.disabled=true);
    return;
  }
  empty.style.display='none';

  tbody.innerHTML = data.map(h => `
    <tr>
      <td><img class="thumb" src="${h.thumb}" alt="thumb"></td>
      <td>${h.filename}</td>
      <td>${h.crop || '-'}</td>
      <td><span class="badge">${h.label}</span></td>
      <td>${h.confidence}</td>
      <td>${fmtDate(h.when)}</td>
    </tr>`).join('');

  btnClear?.addEventListener('click', ()=>{
    if(confirm('Clear local history?')){ clearHistory(); location.reload(); }
  });
  btnExport?.addEventListener('click', exportCSV);
}

window.PDD = { initPredictPage, initHistoryPage };
document.addEventListener('DOMContentLoaded', () => {
  const path = window.location.pathname;
  if (path.startsWith('/predict')) {
    if (window.PDD?.initPredictPage) window.PDD.initPredictPage();
  } else if (path.startsWith('/history')) {
    if (window.PDD?.initHistoryPage) window.PDD.initHistoryPage();
  }
});