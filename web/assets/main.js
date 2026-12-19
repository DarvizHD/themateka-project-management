import { api } from './api.js';
import { byId, message, showCorpus, showModel, showResult, showRows, showSelection } from './view.js';

const MAX_UPLOAD = 10 * 1024 ** 2;

function navigate() {
  const view = location.hash === '#train' ? 'train' : 'sort';
  const changed = byId(`${view}-view`).hidden;
  for (const id of ['sort', 'train']) byId(`${id}-view`).hidden = view !== id;
  for (const link of document.querySelectorAll('[data-view]')) {
    if (link.dataset.view === view) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  if (changed) window.scrollTo(0, 0);
}
window.addEventListener('hashchange', navigate);
document.querySelector('.skip-link').addEventListener('click', event => {
  event.preventDefault();
  byId('workspace').focus();
});
navigate();

function filePicker(prefix, onChange, onError) {
  const input = byId(`${prefix}-file`);
  const zone = byId(`${prefix}-drop`);
  const pick = byId(`${prefix}-pick`);
  const selection = byId(`${prefix}-selection`);
  let file = null;
  let busy = false;

  function draw() {
    pick.disabled = busy;
    showSelection(selection, file, () => { select(null); pick.focus(); }, busy);
  }

  function select(next) {
    if (busy) return;
    file = null;
    input.value = '';
    if (next && /\.zip$/i.test(next.name) && next.size <= MAX_UPLOAD) file = next;
    draw();
    onChange(file);
    if (next && !file) onError(next.size > MAX_UPLOAD ? 'ZIP должен весить не больше 10 МиБ.' : 'Выберите файл с расширением .zip.');
  }

  pick.addEventListener('click', () => input.click());
  input.addEventListener('change', () => select(input.files[0] ?? null));
  for (const type of ['dragenter', 'dragover']) zone.addEventListener(type, event => {
    if (!Array.from(event.dataTransfer.types).includes('Files')) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = busy ? 'none' : 'copy';
    if (!busy) zone.classList.add('dragging');
  });
  zone.addEventListener('dragleave', event => { if (!zone.contains(event.relatedTarget)) zone.classList.remove('dragging'); });
  zone.addEventListener('drop', event => {
    event.preventDefault();
    zone.classList.remove('dragging');
    if (busy || !event.dataTransfer.files.length) return;
    if (event.dataTransfer.files.length !== 1) {
      select(null);
      onError('Загрузите один ZIP-архив за раз.');
    } else select(event.dataTransfer.files[0]);
  });
  return { get file() { return file; }, select, busy(value) { busy = value; zone.classList.remove('dragging'); draw(); } };
}

const preventFileNavigation = event => {
  if (Array.from(event.dataTransfer?.types ?? []).includes('Files')) event.preventDefault();
};
window.addEventListener('dragover', preventFileNavigation);
window.addEventListener('drop', preventFileNavigation);

let model, sortReport, corpus;
let sorting = false;
let downloading = false;
let preparing = false;
let training = false;
let resetting = false;

const sortPicker = filePicker('sort', () => {
  sortReport = null;
  showResult(null);
  message('sort-status');
  message('download-status');
  updateSortControls();
}, error => message('sort-status', error, 'error'));

function updateSortControls() {
  sortPicker.busy(sorting);
  byId('sort-submit').disabled = sorting || !sortPicker.file;
  byId('sort-demo').disabled = sorting;
  byId('download').disabled = downloading || sorting;
}

async function sort(file = sortPicker.file, example = false) {
  if (sorting || (!example && !file)) return;
  // Select the example after fetching it, without allowing user changes mid-request.
  sorting = true;
  sortReport = null;
  showResult(null);
  updateSortControls();
  message('download-status');
  message('sort-status', example ? 'Загружаем пример…' : 'Распределяем тексты…');
  try {
    if (example) {
      file = await api.example();
      sortPicker.busy(false);
      sortPicker.select(file);
      message('sort-status', 'Распределяем тексты…');
    }
    sortReport = await api.classify(file);
    showResult(sortReport, file.name);
    message('sort-status');
    if (!byId('sort-view').hidden) byId('result-title').focus();
  } catch (error) {
    message('sort-status', error.message, 'error');
    if (!byId('sort-view').hidden) {
      byId('sort-status').tabIndex = -1;
      byId('sort-status').focus();
    }
  } finally {
    sorting = false;
    updateSortControls();
  }
}

byId('sort-submit').addEventListener('click', () => sort());
byId('sort-demo').addEventListener('click', () => sort(null, true));
byId('topic-filter').addEventListener('change', event => { if (sortReport) showRows(sortReport, event.target.value); });
byId('download').addEventListener('click', async () => {
  if (!sortReport || downloading) return;
  downloading = true;
  const report = sortReport;
  updateSortControls();
  message('download-status', 'Готовим ZIP к скачиванию…');
  try {
    const blob = await api.archive(report.download_url);
    const path = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = path;
    link.download = 'themateka-result.zip';
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(path), 1000);
    if (report === sortReport) message('download-status');
  } catch (error) {
    if (report === sortReport) message('download-status', error.message, 'error');
  } finally {
    downloading = false;
    updateSortControls();
  }
});

const trainPicker = filePicker('train', () => {
  corpus = null;
  showCorpus(null);
  message('train-status');
  message('fit-status');
  updateTrainControls();
}, error => message('train-status', error, 'error'));

function updateTrainControls() {
  trainPicker.busy(preparing || training);
  byId('inspect').disabled = preparing || training || !trainPicker.file;
  byId('topic-count').disabled = preparing || training || !(corpus?.max_topics >= 2);
  byId('train-submit').disabled = preparing || training || resetting || !(corpus?.max_topics >= 2);
  byId('reset-open').disabled = training || resetting;
}

byId('inspect').addEventListener('click', async () => {
  if (!trainPicker.file || preparing || training) return;
  preparing = true;
  corpus = null;
  showCorpus(null);
  message('fit-status');
  updateTrainControls();
  message('train-status', 'Проверяем состав корпуса…');
  try {
    corpus = await api.inspect(trainPicker.file);
    showCorpus(corpus);
    message('train-status');
    if (!byId('train-view').hidden) byId('prepare-title').focus();
  } catch (error) {
    message('train-status', error.message, 'error');
  } finally {
    preparing = false;
    updateTrainControls();
  }
});

function applyModel(next) {
  model = next;
  showModel(model);
}

byId('training-form').addEventListener('submit', async event => {
  event.preventDefault();
  if (!trainPicker.file || !corpus || training || preparing || resetting) return;
  const count = byId('topic-count').valueAsNumber;
  training = true;
  updateTrainControls();
  message('fit-status', 'Обучаем модель. Текущая модель доступна для сортировки.');
  message('reset-status');
  try {
    applyModel(await api.train(trainPicker.file, count));
    message('fit-status', 'Модель обучена, сохранена и уже используется для сортировки.');
  } catch (error) {
    message('fit-status', error.message, 'error');
  } finally {
    training = false;
    updateTrainControls();
  }
});

const dialog = byId('reset-dialog');
byId('reset-open').addEventListener('click', () => {
  dialog.returnValue = 'cancel';
  dialog.showModal();
});
dialog.addEventListener('close', async () => {
  if (dialog.returnValue !== 'confirm' || training || resetting) return;
  resetting = true;
  updateTrainControls();
  message('fit-status');
  message('reset-status', 'Восстанавливаем стартовую модель…');
  try {
    applyModel(await api.reset());
    message('reset-status', 'Стартовая модель восстановлена.');
  } catch (error) {
    message('reset-status', error.message, 'error');
  } finally {
    resetting = false;
    updateTrainControls();
  }
});

api.model().then(next => { if (!model) applyModel(next); }).catch(error => { if (!model) showModel(null, error.message); });