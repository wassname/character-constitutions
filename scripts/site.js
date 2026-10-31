// Question pages: tick models to compare; the choice is kept in the URL (?models=a,b) so a comparison can be linked. -- PI/Claude
const boxes = [...document.querySelectorAll('.picker input[data-model]')];
if (boxes.length) {
  const wanted = new URLSearchParams(location.search).get('models');
  if (wanted) { const w = wanted.split(','); boxes.forEach(b => b.checked = w.includes(b.dataset.model)); }
  const apply = () => {
    const on = boxes.filter(b => b.checked).map(b => b.dataset.model);
    document.querySelectorAll('.compare .col').forEach(c => c.hidden = !on.includes(c.dataset.model));
    document.querySelector('.compare').style.setProperty('--n', Math.max(on.length, 1));
    const u = new URL(location); u.searchParams.set('models', on.join(',')); history.replaceState(null, '', u);
  };
  boxes.forEach(b => b.addEventListener('change', apply));
  apply();
}


// Questions page: search question text and every reply (search.json); shows matches with a snippet, linked to the reply.
const qs = document.querySelector('[data-qsearch]');
if (qs) {
  const base = document.querySelector('link[href$="style.css"]').getAttribute('href').replace('style.css', '');
  let idx = null;
  const esc = s => s.replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  const run = () => {
    const t = qs.value.trim().toLowerCase(), out = document.querySelector('[data-qhits]'), list = document.querySelector('[data-qlist]');
    if (t.length < 3) { out.innerHTML = ''; list.hidden = false; return; }
    list.hidden = true;
    const hits = idx.filter(d => d.text.toLowerCase().includes(t));
    out.innerHTML = `<p class="by">${hits.length} matches</p>` + hits.slice(0, 60).map(d => {
      const i = d.text.toLowerCase().indexOf(t), a = Math.max(0, i - 90), b = Math.min(d.text.length, i + t.length + 90);
      const snip = (a ? '…' : '') + esc(d.text.slice(a, i)) + '<mark>' + esc(d.text.slice(i, i + t.length)) + '</mark>' + esc(d.text.slice(i + t.length, b)) + (b < d.text.length ? '…' : '');
      return `<div class="hit"><a href="${base}${d.href}">${esc(d.title)}</a> <span class="by">${esc(d.who)}${d.turn ? ' · turn ' + d.turn : ''}</span><p>${snip}</p></div>`;
    }).join('');
  };
  const go = async () => { idx = idx || await (await fetch(base + 'search.json')).json(); run();
    const u = new URL(location); qs.value ? u.searchParams.set('s', qs.value) : u.searchParams.delete('s'); history.replaceState(null, '', u); };
  qs.addEventListener('input', go);
  const s0 = new URLSearchParams(location.search).get('s'); if (s0) { qs.value = s0; go(); }  // ?s=term links to a search
}
