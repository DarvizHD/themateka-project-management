import numpy as np
import pytest

from topicdesk.demo import BUILTIN_TEXTS, EXAMPLE_DOCUMENTS
from topicdesk.domain.model import UNKNOWN, prepare_training, train
from topicdesk.domain.text import prepare
from topicdesk.errors import UserError
from topicdesk.storage import ModelStore


def test_preparation_normalizes_stems_and_removes_noise():
    assert prepare('Ещё ёжики и ёжика — The SERVER servers и 2026!') == 'ежик ежик server server'
    raw = ['Модели обрабатывают разные документы.', 'ДОКУМЕНТЫ разные обрабатывают модели!',
           'да или нет', 'Trees forests rivers mountains.']
    data = prepare_training(raw)
    assert data.excluded == 2
    assert data.max_topics == 2
    assert data.surface['документ'] == 'документы'
    assert data.surface['forest'] == 'forests'


def test_demo_assignments_are_based_on_content_and_can_be_unknown():
    model = train(prepare_training(BUILTIN_TEXTS), 4, 'builtin')
    predictions = model.predict(list(EXAMPLE_DOCUMENTS.values()))
    groups = [predictions[index][0] for index in range(0, 8, 2)]
    assert len(set(topic.id for topic in groups)) == 4
    for (topic, score), (peer, peer_score) in zip(predictions[0:8:2], predictions[1:8:2], strict=True):
        assert topic == peer
        assert 0.25 <= score <= 1 and 0.25 <= peer_score <= 1
    assert predictions[-1] == (UNKNOWN, None)
    assert model.predict(['облигации', '!!!', 'и или да']) == [(UNKNOWN, None)] * 3


def test_npz_roundtrip_keeps_parameters_and_predictions(tmp_path):
    model = train(prepare_training(BUILTIN_TEXTS), 4, 'builtin')
    store = ModelStore(tmp_path / 'data' / 'model.npz')
    store.save(model)
    loaded = store.load()
    assert loaded.info() == model.info()
    np.testing.assert_array_equal(loaded.idf, model.idf)
    np.testing.assert_array_equal(loaded.components, model.components)
    assert not loaded.components.flags.writeable
    texts = list(EXAMPLE_DOCUMENTS.values())
    assert loaded.predict(texts) == model.predict(texts)


def test_insufficient_information_is_rejected():
    with pytest.raises(UserError, match='больше разных'):
        train(prepare_training(['случайный короткий текст', 'это так']), 4)


def test_corrupt_persisted_model_requires_explicit_recovery(tmp_path):
    path = tmp_path / 'model.npz'
    path.write_bytes(b'broken')
    with pytest.raises(RuntimeError, match='Не удалось загрузить модель'):
        ModelStore(path).load()
    assert path.read_bytes() == b'broken'