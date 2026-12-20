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
  if (!get('pin')) get('sample').onchange = event => { location.href = '/?row=' + event.target.value; };
  form.querySelectorAll('#more input').forEach(field => {
    field.addEventListener('invalid', () => { get('more').open = true; });
  });
}
if (form && get('pin')) {
  let timer, controller, generation = 0, current, pinned;
  const money = value => '€' + value.toFixed(2);
  const percent = p => (p*100).toFixed(1) + '%';
  // One response covers all versions of the same booking. Switching models
  // changes only the displayed result and never changes the booking inputs.
  let results, nights;
  const choices = [...document.querySelectorAll('.choice')];
  const selected = {};
  const params = new URLSearchParams(location.search);
  const versionName = v => v === 'tuned' ? 'Tuned' : 'Baseline';
  const decision = item => item.canceled ? 'Likely to cancel' : 'Likely to stay';
  function selectModel(choice, version) {
    const task = choice.dataset.task;
    const menu = get(task);
    const buttons = [...choice.querySelectorAll('button')];
    for (const button of buttons) {
      button.disabled = !results || !results[menu.value + '_' + button.dataset.version];
    }
    if (results && !results[menu.value + '_' + version]) {
      version = buttons.find(b => !b.disabled)?.dataset.version || 'unavailable';
    }
    for (const button of buttons) {
      button.setAttribute('aria-pressed', button.dataset.version === version);
    }
    selected[task] = {
      key: menu.value + '_' + version, version,
      label: menu.selectedOptions[0].textContent + ' · ' + versionName(version)
    };
  }
  for (const choice of choices) {
    const menu = get(choice.dataset.task);
    const saved = params.get(menu.id);
    const option = [...menu.options].find(o => !o.disabled && saved === o.value);
    const first = [...menu.options].find(o => !o.disabled);
    if (option || first) menu.value = (option || first).value;
    else {
      menu.add(new Option('Not trained locally', 'unavailable', true, true));
      menu.disabled = true;
    }
    const version = params.get(menu.id + '_version') === 'baseline' ? 'baseline' : 'tuned';
    selectModel(choice, version);
    menu.onchange = () => {
      selectModel(choice, selected[menu.id].version);
      if (results) display();
    };
    for (const button of choice.querySelectorAll('button')) {
      button.onclick = () => {
        selectModel(choice, button.dataset.version);
        if (results) display();
      };
    }
  }
  get('sample').onchange = event => {
    const next = new URLSearchParams({row:event.target.value});
    for (const choice of choices) {
      const task = choice.dataset.task;
      next.set(task, get(task).value);
      next.set(task + '_version', selected[task].version);
    }
    location.href = '/?' + next;
  };

  function display() {
    const {regression, classification, clustering} = selected;
    const {rate} = results[regression.key];
    const risk = results[classification.key];
    const segment = results[clustering.key];
    current = {rate, ...risk, segment, names:[regression, classification, ...(segment?[clustering]:[])].map(m => m.label)};
    get('rate-model').textContent = regression.label;
    get('risk-model').textContent = classification.label;
    get('rate').textContent = money(rate);
    get('nights').textContent = nights + (nights===1?' night':' nights');
    get('total').textContent = money(nights*rate) + ' estimated room total';
    get('risk').textContent = percent(risk.risk);
    get('decision').textContent = decision(risk);
    get('fill').style.width = percent(risk.risk);
    get('segment-result').hidden = !segment;
    if (segment) {
      get('group-model').textContent = clustering.label;
      get('cluster').textContent = 'Group ' + segment.group;
      get('interpretation').textContent = segment.description;
    }
    get('figures').hidden = false;
    get('figures').parentElement.classList.remove('busy');
    get('show-all').disabled = false;
    compare();
  }

  get('show-all').onclick = () => {
    if (!results) return;
    const data = new FormData(form);
    const lead = +data.get('LeadTime');
    get('comparison-input').textContent = data.get('arrival') + ' · ' + get('nights').textContent +
      ' · Room ' + data.get('ReservedRoomType') + ' · ' + lead + (lead === 1 ? ' day' : ' days') +
      ' ahead. Highlighted cells are on your ticket.';
    for (const cell of document.querySelectorAll('[data-output]')) {
      const key = cell.dataset.output;
      const item = results[key];
      cell.classList.toggle('active',Object.values(selected).some(m => m.key === key));
      cell.textContent = '';
      if (!item) { cell.textContent = 'Not trained locally'; continue; }
      if ('rate' in item) cell.textContent = money(item.rate);
      else if ('risk' in item) {
        cell.textContent = (100*item.risk).toFixed(2) + '% · ' + (item.canceled?'Cancel':'Stay');
      } else {
        cell.textContent = 'Group ' + item.group + ' · ' + item.count + ' groups';
        const profile = document.createElement('small');
        profile.textContent = item.description;
        cell.append(profile);
      }
    }
    get('all-results').showModal();
    get('all-results').scrollTop = 0;
  };
  get('close-all').onclick = () => get('all-results').close();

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
    if (pinned.segment) summary.textContent += ' · Group ' + pinned.segment.group;
    container.append(summary);
    const names = document.createElement('small');
    names.textContent = pinned.names.join(' / ');
    container.append(names);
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
    results = null;
    get('show-all').disabled = true;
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
    nights = +data.get('StaysInWeekNights') + +data.get('StaysInWeekendNights');
    get('state').textContent = 'Updating…';
    timer = setTimeout(async () => {
      controller = new AbortController();
      try {
        const then = performance.now();
        const response = await fetch('/predict', {method:'POST',body:data,signal:controller.signal});
        const result = await response.json();
        if (id !== generation) return;
        if (!response.ok) throw new Error(result.error || 'Check the booking details.');
        results = result.results;
        for (const choice of choices) selectModel(choice, selected[choice.dataset.task].version);
        display();
        get('state').textContent = 'Live prediction · ' + Math.round(performance.now()-then) + ' ms';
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
  form.addEventListener('input', e => {
    if (!e.target.closest('.choices')) forecast(220);
  });
  form.addEventListener('submit', event => { event.preventDefault(); forecast(0); });
  form.addEventListener('reset', () => {
    const menus = choices.map(c => get(c.dataset.task));
    const values = menus.map(m => m.value);
    setTimeout(() => {
      menus.forEach((m,i) => m.value = values[i]);
      forecast(0);
    },0);
  });
  forecast(0);
}
