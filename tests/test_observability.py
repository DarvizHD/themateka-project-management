from fastapi.testclient import TestClient

from topicdesk.api import create_app
from topicdesk.archives import EXTENSIONS, MAX_DOCS, MAX_ENTRIES, MAX_TEXT, MAX_TOTAL, MAX_UPLOAD
from topicdesk.domain.model import MAX_TOPICS, MIN_TOPICS


def test_health_tracks_active_model_after_training_and_reset(tmp_path):
    with TestClient(create_app(tmp_path / 'model.npz')) as client:
        def check():
            model = client.get('/api/model').json()
            response = client.get('/api/health')
            assert response.status_code == 200
            assert response.headers['cache-control'] == 'no-store'
            assert response.json() == {'status': 'ok', 'model_version': model['version'],
                                       'model_source': model['source']}
            return model['version']

        original = check()
        payload = client.get('/api/examples/training.zip').content
        trained = client.post('/api/model/train', files={'file': ('training.zip', payload, 'application/zip')},
                              data={'topics': 3})
        assert trained.status_code == 200
        assert trained.json()['source'] == 'custom'
        assert check() != original
        assert client.post('/api/model/reset').status_code == 200
        assert client.get('/api/health').json()['model_source'] == 'builtin'
        check()


def test_limits_match_archive_and_model_constants(tmp_path):
    with TestClient(create_app(tmp_path / 'model.npz')) as client:
        response = client.get('/api/limits')
        assert response.status_code == 200
        assert response.headers['cache-control'] == 'no-store'
        assert response.json() == {
            'max_upload_bytes': MAX_UPLOAD, 'max_document_bytes': MAX_TEXT,
            'max_total_bytes': MAX_TOTAL, 'max_documents': MAX_DOCS, 'max_entries': MAX_ENTRIES,
            'min_topics': MIN_TOPICS, 'max_topics': MAX_TOPICS, 'extensions': sorted(EXTENSIONS),
        }


def test_observability_contracts_are_described_by_openapi(tmp_path):
    with TestClient(create_app(tmp_path / 'model.npz')) as client:
        schema = client.get('/openapi.json').json()
        for path, name in [('/api/health', 'HealthInfo'), ('/api/limits', 'ServiceLimits')]:
            contract = schema['paths'][path]['get']['responses']['200']['content']['application/json']['schema']
            assert contract['$ref'] == '#/components/schemas/' + name
            assert set(schema['components']['schemas'][name]['required']) == set(
                schema['components']['schemas'][name]['properties'])