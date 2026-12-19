"use strict";
const get = id => document.getElementById(id);
const segment = get('segment');
if (segment) segment.addEventListener('change', () => segment.form.submit());
for (const bar of document.querySelectorAll('.barcol')) {
  const inspect = () => { get('inspect').textContent = bar.title; };
  for (const event of ['mouseenter', 'focus', 'click']) bar.addEventListener(event, inspect);
}
const form = get('booking');
if (form) {
  get('sample').onchange = event => { location.href = '/?row=' + event.target.value; };
  form.querySelectorAll('#more input').forEach(field => {
    field.addEventListener('invalid', () => { get('more').open = true; });
  });
}
if (form && get('pin')) {
  let timer, controller, generation = 0, current, pinned;
  const money = value => '€' + value.toFixed(2);
  const percent = p => (p*100).toFixed(1) + '%';
  function compare() {
    const container = get('compare');
    get('pin').textContent = pinned ? 'Clear saved forecast' : 'Save for comparison';
    get('pin').disabled = !pinned && !current;
    container.hidden = !pinned;
    if (!pinned) return;
    container.replaceChildren();
    const title = document.createElement('h3');
    title.textContent = 'Saved forecast';
    container.append(title);
    const summary = document.createElement('p');
    summary.textContent = money(pinned.rate) + ' / night · ' + percent(pinned.risk) + ' risk';
    container.append(summary);
    if (!current) return;
    const delta = document.createElement('p');
    const diff = current.rate - pinned.rate;
    const points = 100*(current.risk-pinned.risk);
    delta.textContent = 'Change  ' + (diff>=0?'+':'−') + money(Math.abs(diff)) + ' / night, '
      + (points>=0?'+':'') + points.toFixed(1) + ' percentage points';
    container.append(delta);
  }
  function forecast(delay) {
    clearTimeout(timer);
    controller?.abort();
    const id = ++generation;
    current = null;
    compare();
    get('error').textContent = '';
    get('figures').hidden = true;
    get('figures').parentElement.classList.add('busy');
    get('nights').textContent = '';
    if (form.querySelector(':invalid')) {
      get('state').textContent = 'Complete the highlighted fields to see an estimate.';
      return;
    }
    const data = new FormData(form);
    const nights = +data.get('StaysInWeekNights') + +data.get('StaysInWeekendNights');
    get('state').textContent = 'Updating…';
    timer = setTimeout(async () => {
      controller = new AbortController();
      try {
        const then = performance.now();
        const response = await fetch('/predict', {method:'POST',body:data,signal:controller.signal});
        const result = await response.json();
        if (id !== generation) return;
        if (!response.ok) throw new Error(result.error || 'Check the booking details.');
        current = result;
        get('rate').textContent = money(result.rate);
        get('nights').textContent = nights + (nights===1?' night':' nights');
        get('total').textContent = money(nights*result.rate) + ' estimated room total';
        get('risk').textContent = percent(result.risk);
        get('decision').textContent = result.canceled?'Likely to cancel':'Likely to stay';
        get('fill').style.width = percent(result.risk);
        get('figures').hidden = false;
        get('figures').parentElement.classList.remove('busy');
        get('state').textContent = 'Live prediction · ' + Math.round(performance.now()-then) + ' ms';
        compare();
      } catch (error) {
        if (id !== generation || error.name === 'AbortError') return;
        const message = error instanceof TypeError || error instanceof SyntaxError ?
          'Cannot get a forecast. Check the local server and retry.' : error.message;
        get('error').textContent = message;
        get('state').textContent = message;
      }
    },delay);
  }
  get('pin').onclick = () => { pinned = pinned ? null : current; compare(); };
  form.addEventListener('input', () => forecast(220));
  form.addEventListener('submit', event => { event.preventDefault(); forecast(0); });
  form.addEventListener('reset', () => setTimeout(() => forecast(0),0));
  forecast(0);
}
