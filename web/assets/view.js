export const byId = id => document.getElementById(id);
const COLORS = ['#497754', '#a05937', '#687da0', '#8a6c38', '#8b688e', '#3e7d77', '#915c73'];
const NUMBER = new Intl.NumberFormat('ru-RU');
const PERCENT = new Intl.NumberFormat('ru-RU', { style: 'percent', maximumFractionDigits: 1 });
const DATE = new Intl.DateTimeFormat('ru-RU', { dateStyle: 'medium', timeStyle: 'short' });

function node(tag, className = '', text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function icon(id) {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  const use = document.createElementNS(ns, 'use');
  svg.setAttribute('aria-hidden', 'true');
  use.setAttribute('href', `/assets/icons.svg#${id}`);
  svg.append(use);
  return svg;
}

const color = id => id === 'unknown' ? '#6b796e' : COLORS[(Number(id.slice(1)) - 1) % COLORS.length];

function dot(topic) {
  const element = node('span', 'topic-dot');
  element.style.setProperty('--topic-color', color(topic.id));
  element.setAttribute('aria-hidden', 'true');
  return element;
}

function stats(container, values) {
  container.replaceChildren(...values.map(([value, name]) => {
    const stat = node('div', 'stat');
    stat.append(node('strong', '', NUMBER.format(value)), node('span', '', name));
    return stat;
  }));
}

function bytes(size) {
  if (size >= 1024 ** 2) return `${NUMBER.format(Math.round(size / 1024 ** 2 * 10) / 10)} МиБ`;
  if (size >= 1024) return `${NUMBER.format(Math.round(size / 1024 * 10) / 10)} КиБ`;
  return `${size} Б`;
}

function skippedText(skipped) {
  const names = { unsupported: 'другой формат или скрытые файлы', encoding: 'нечитаемый текст', empty: 'пустые файлы' };
  return Object.entries(skipped).map(([key, count]) => `${names[key] ?? key}: ${count}`).join('; ');
}

export function message(id, text = '', kind = 'notice') {
  const element = byId(id);
  element.textContent = text;
  element.dataset.kind = kind;
  element.hidden = !text;
}

export function showSelection(container, file, onRemove, disabled = false) {
  container.hidden = !file;
  container.replaceChildren();
  if (!file) return;
  const remove = node('button');
  remove.type = 'button';
  remove.disabled = disabled;
  remove.setAttribute('aria-label', 'Убрать выбранный архив');
  remove.append(icon('close'));
  remove.addEventListener('click', onRemove);
  container.append(icon('file'), node('strong', '', file.name), node('span', 'muted small', bytes(file.size)), remove);
}

export function showModel(model, loadError = '') {
  for (const [id, detailed] of [['model-preview', false], ['model-details', true]]) {
    const area = byId(id);
    if (!model) {
      area.replaceChildren(node('p', 'muted', loadError || 'Загружаем состояние модели…'));
      continue;
    }
    const figures = node('dl', 'model-stats');
    const values = [['темы', model.topics.length], ['текстов', model.document_count]];
    if (detailed) values.push(['признаков', model.feature_count]);
    for (const [term, value] of values) {
      const pair = node('div');
      pair.append(node('dt', '', term), node('dd', '', NUMBER.format(value)));
      figures.append(pair);
    }
    const topics = node('ul', `topic-list${detailed ? ' defined' : ''}`);
    for (const topic of model.topics) {
      const item = node('li');
      item.append(dot(topic), node(detailed ? 'strong' : 'span', '', topic.label));
      if (detailed) item.append(node('small', '', topic.keywords.join(', ')));
      topics.append(item);
    }
    area.replaceChildren(node('span', 'status-tag', model.source === 'builtin' ? 'Стартовая модель' : 'Своя модель'), figures, topics);
    if (detailed) area.append(node('p', 'model-meta muted small', `Версия ${model.version} · ${DATE.format(new Date(model.trained_at))}`));
  }
  byId('reset-open').hidden = model?.source !== 'custom';
}

export function showCorpus(corpus) {
  byId('training-options').hidden = !corpus;
  if (!corpus) return;
  stats(byId('corpus-stats'), [[corpus.documents, 'Читаемых'], [corpus.usable, 'К обучению'], [corpus.excluded, 'После очистки исключено']]);
  const details = [`Объём текстов: ${bytes(corpus.size)}`];
  details.push(`Кодировки: ${Object.entries(corpus.encodings).map(([name, count]) => `${name} (${count})`).join(', ')}`);
  if (Object.keys(corpus.skipped).length) details.push(`Пропущены в ZIP: ${skippedText(corpus.skipped)}`);
  byId('corpus-details').textContent = `${details.join('. ')}.`;
  const count = byId('topic-count');
  count.max = Math.max(2, corpus.max_topics);
  count.value = corpus.suggested_topics ?? '';
  byId('topic-hint').textContent = corpus.max_topics < 2 ?
    'Для обучения нужно минимум два разных текста, в каждом — от трёх значимых слов.' :
    `Для этого корпуса доступно от 2 до ${corpus.max_topics} тем. Лучше начинать с небольшого числа.`;
}

export function showResult(report, archiveName) {
  byId('results').hidden = !report;
  if (!report) return;
  const skipped = Object.values(report.skipped).reduce((a, b) => a + b, 0);
  byId('result-meta').textContent = `${archiveName} · модель ${report.model_version}${skipped ? ` · пропущено: ${skippedText(report.skipped)}` : ''}`;
  stats(byId('result-totals'), [[report.documents, 'Документов'], [report.topics.filter(topic => topic.id !== 'unknown').length, 'Тем найдено'], [report.documents - report.assigned, 'Без темы']]);

  const filter = byId('topic-filter');
  filter.replaceChildren(new Option('Все темы', ''));
  const distribution = byId('distribution');
  distribution.replaceChildren();
  for (const topic of report.topics) {
    filter.add(new Option(`${topic.label} (${topic.count})`, topic.id));
    const row = node('div', 'bar-row');
    const label = node('span');
    label.append(dot(topic), node('strong', '', topic.label));
    const track = node('div', 'bar-track');
    track.setAttribute('aria-hidden', 'true');
    const fill = node('div', 'bar-fill');
    fill.style.width = `${100 * topic.count / report.documents}%`;
    fill.style.setProperty('--topic-color', color(topic.id));
    track.append(fill);
    row.append(label, node('span', '', NUMBER.format(topic.count)), track);
    distribution.append(row);
  }
  showRows(report, '');
}

export function showRows(report, filter) {
  const topics = new Map(report.topics.map(topic => [topic.id, topic.label]));
  const rows = report.files.filter(file => !filter || file.topic_id === filter).map(file => {
    const row = node('tr');
    const name = node('td', '', file.name);
    name.title = file.path;
    row.append(name, node('td', '', topics.get(file.topic_id)), node('td', '', file.score === null ? '—' : PERCENT.format(file.score)));
    return row;
  });
  byId('result-rows').replaceChildren(...rows);
}