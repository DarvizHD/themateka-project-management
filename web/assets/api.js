async function request(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error('Не удалось связаться с сервером. Проверьте подключение и повторите попытку.');
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const error = typeof body?.detail === 'string' ? body.detail :
      response.status === 422 ? 'Проверьте файл и параметры запроса.' : `Сервер не смог выполнить запрос (${response.status}).`;
    throw new Error(error);
  }
  return response;
}

function upload(path, file, fields = {}) {
  const body = new FormData();
  body.set('file', file);
  for (const [key, value] of Object.entries(fields)) body.set(key, value);
  return request(path, { method: 'POST', body }).then(response => response.json());
}

export const api = {
  model: () => request('/api/model', { cache: 'no-store' }).then(response => response.json()),
  example: async () => {
    const response = await request('/api/examples/sort.zip');
    return new File([await response.blob()], 'пример-текстов.zip', { type: 'application/zip' });
  },
  classify: file => upload('/api/sort', file),
  inspect: file => upload('/api/corpus/inspect', file),
  train: (file, topics) => upload('/api/model/train', file, { topics }),
  reset: () => request('/api/model/reset', { method: 'POST' }).then(response => response.json()),
  archive: url => request(url, { cache: 'no-store' }).then(response => response.blob()),
};