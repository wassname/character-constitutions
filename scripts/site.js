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
