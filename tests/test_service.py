from threading import Event, Thread

import pytest

from topicdesk.archives import read_archive
from topicdesk.errors import UserError
from topicdesk.service import ExportCache, Workspace, example_archive
from topicdesk.storage import ModelStore


def test_failed_persistence_leaves_previous_model_active(tmp_path, monkeypatch):
    store = ModelStore(tmp_path / 'model.npz')
    workspace = Workspace(store)
    previous = workspace.model

    def reject_save(_model):
        raise OSError('disk unavailable')

    with monkeypatch.context() as context:
        context.setattr(store, 'save', reject_save)
        with pytest.raises(OSError, match='disk unavailable'):
            workspace.reset()
    assert workspace.model is previous
    assert store.load().version == previous.version
    assert workspace.reset().version != previous.version


def test_inference_works_during_training_and_second_fit_is_rejected(tmp_path, monkeypatch):
    workspace = Workspace(ModelStore(tmp_path / 'model.npz'))
    previous = workspace.model
    save = workspace.store.save
    pending, finish = Event(), Event()
    outcome = []

    def wait_then_save(model):
        pending.set()
        if not finish.wait(5):
            raise TimeoutError('test did not release persistence')
        save(model)

    def fit():
        outcome.append(workspace.train(read_archive(example_archive(training=True)), 3))

    monkeypatch.setattr(workspace.store, 'save', wait_then_save)
    thread = Thread(target=fit)
    thread.start()
    try:
        assert pending.wait(5)
        with pytest.raises(UserError) as error:
            workspace.reset()
        assert error.value.status == 409
        report, _ = workspace.classify(read_archive(example_archive()))
        assert report['model_version'] == previous.version
    finally:
        finish.set()
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert len(outcome) == 1 and outcome[0] is workspace.model
    assert workspace.model.version != previous.version


def test_export_cache_evicts_old_results_under_memory_pressure():
    cache = ExportCache(max_bytes=6, max_items=2)
    first = cache.put(b'aaa')
    second = cache.put(b'bbb')
    third = cache.put(b'cccc')
    assert cache.get(third) == b'cccc'
    for token in (first, second):
        with pytest.raises(UserError) as error:
            cache.get(token)
        assert error.value.status == 404