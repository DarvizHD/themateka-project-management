from io import BytesIO
import json
from zipfile import ZipFile

from fastapi.testclient import TestClient
import pytest

from topicdesk.api import MAX_BODY, create_app
from topicdesk.archives import write_archive
from topicdesk.demo import EXAMPLE_DOCUMENTS
from topicdesk.service import ExportCache


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path / 'model.npz')) as client:
        yield client


def files(payload, name='fixture.zip'):
    return {'file': (name, payload, 'application/zip')}


def verify_zip(content):
    with ZipFile(BytesIO(content)) as archive:
        assert archive.testzip() is None
        report = json.loads(archive.read('report.json'))
        assert report['documents'] == 9 and report['assigned'] == 8
        assert len(report['topics']) == 5
        assert set(archive.namelist()) == {'report.json', *(row['path'] for row in report['files'])}
        for row in report['files']:
            assert archive.read(row['path']) == EXAMPLE_DOCUMENTS[row['name']].encode('utf-8')
        return report


def test_static_api_and_openapi(client):
    assert '<html lang="ru">' in client.get('/').text
    assert client.get('/assets/main.js').status_code == 200
    assert client.get('/docs').status_code == 200
    schema = client.get('/openapi.json').json()
    archive = schema['paths']['/api/sort/archive']['post']['responses']['200']['content']
    assert archive['application/zip']['schema']['format'] == 'binary'
    assert 'download_url' in schema['components']['schemas']['SortResponse']['properties']


def test_sort_report_download_and_direct_export(client):
    payload = client.get('/api/examples/sort.zip').content
    response = client.post('/api/sort', files=files(payload))
    assert response.status_code == 200, response.text
    report = response.json()
    download = client.get(report.pop('download_url'))
    assert download.headers['content-type'] == 'application/zip'
    assert download.headers['cache-control'] == 'no-store'
    assert verify_zip(download.content) == report
    response = client.post('/api/sort/archive', files=files(payload))
    assert response.headers['content-disposition'] == 'attachment; filename="themateka-result.zip"'
    assert verify_zip(response.content) == report


def test_archive_keeps_windows_encoded_file_even_when_unclassified(client):
    raw = 'Гончар замесил глину и обточил кувшин.'.encode('cp1251')
    response = client.post('/api/sort/archive', files=files(write_archive([('один.txt', raw), ('empty.txt', b'')])))
    assert response.status_code == 200
    with ZipFile(BytesIO(response.content)) as archive:
        assert archive.read('00-без-темы/один.txt') == raw
        report = json.loads(archive.read('report.json'))
        assert report['files'][0]['encoding'] == 'Windows-1251'
        assert report['skipped'] == {'empty': 1}


@pytest.mark.parametrize(('payload', 'name'), [(b'broken', 'broken.zip'), (b'raw', 'text.txt'),
                                               (write_archive([('empty.txt', b' ')]), 'empty.zip')])
def test_rejects_bad_uploads(client, payload, name):
    response = client.post('/api/sort', files=files(payload, name))
    assert response.status_code == 422 and response.json()['detail']


def test_upload_limit_checks_stream_not_just_header(client):
    body = (b'x' * (1024 * 1024) for _ in range(MAX_BODY // (1024 * 1024) + 1))
    assert client.post('/api/sort', content=body, headers={'content-type': 'application/octet-stream'}).status_code == 413


def test_inspect_train_use_persist_and_reset(tmp_path):
    path = tmp_path / 'model.npz'
    with TestClient(create_app(path)) as client:
        startup = client.get('/api/model').json()
        assert startup['source'] == 'builtin' and path.is_file()
        payload = client.get('/api/examples/training.zip').content
        tiny = write_archive([('short.txt', 'не да нет'.encode('utf-8'))])
        assert client.post('/api/corpus/inspect', files=files(tiny)).json()['usable'] == 0
        assert client.post('/api/model/train', files=files(tiny), data={'topics': 4}).status_code == 422
        assert client.post('/api/model/train', files=files(payload), data={'topics': 13}).status_code == 422
        assert client.get('/api/model').json() == startup

        summary = client.post('/api/corpus/inspect', files=files(payload)).json()
        assert (summary['documents'], summary['usable'], summary['suggested_topics']) == (24, 24, 4)
        response = client.post('/api/model/train', files=files(payload), data={'topics': 3})
        assert response.status_code == 200, response.text
        custom = response.json()
        assert custom['source'] == 'custom' and len(custom['topics']) == 3 and custom['version'] != startup['version']
        result = client.post('/api/sort', files=files(client.get('/api/examples/sort.zip').content)).json()
        assert result['model_version'] == custom['version']

    with TestClient(create_app(path)) as client:
        assert client.get('/api/model').json() == custom
        assert client.post('/api/model/reset').json()['source'] == 'builtin'
        assert len(client.get('/api/model').json()['topics']) == 4


def test_download_expires(tmp_path):
    clock = [0]
    cache = ExportCache(ttl=1, clock=lambda: clock[0])
    with TestClient(create_app(tmp_path / 'model.npz', cache)) as client:
        url = client.post('/api/sort', files=files(client.get('/api/examples/sort.zip').content)).json()['download_url']
        clock[0] = 2
        assert client.get(url).status_code == 404