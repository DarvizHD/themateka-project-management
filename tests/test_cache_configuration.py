from concurrent.futures import ThreadPoolExecutor

import pytest

from topicdesk.errors import UserError
from topicdesk.service import ExportCache


@pytest.mark.parametrize('ttl', [0, -1, float('inf'), float('-inf'), float('nan'), True, None, '20'])
def test_rejects_invalid_ttl(ttl):
    with pytest.raises(ValueError, match='ttl'):
        ExportCache(ttl=ttl)


@pytest.mark.parametrize('name', ['max_bytes', 'max_items'])
@pytest.mark.parametrize('value', [0, -1, 1.5, True, None, '2'])
def test_rejects_invalid_capacity(name, value):
    with pytest.raises(ValueError, match=name):
        ExportCache(**{name: value})


def test_result_expires_at_exact_ttl_boundary():
    clock = [10.0]
    cache = ExportCache(ttl=0.5, clock=lambda: clock[0])
    token = cache.put(b'result')
    clock[0] = 10.49
    assert cache.get(token) == b'result'
    clock[0] = 10.5
    with pytest.raises(UserError) as error:
        cache.get(token)
    assert error.value.status == 404


def test_item_limit_evicts_oldest_without_exceeding_byte_limit():
    cache = ExportCache(max_items=2, max_bytes=100)
    first, second, third = [cache.put(bytes([n])) for n in range(3)]
    with pytest.raises(UserError) as error:
        cache.get(first)
    assert error.value.status == 404
    assert cache.get(second) == b'\x01'
    assert cache.get(third) == b'\x02'


def test_oversized_result_does_not_evict_existing_result():
    cache = ExportCache(max_bytes=3)
    token = cache.put(b'old')
    with pytest.raises(UserError) as error:
        cache.put(b'large')
    assert error.value.status == 413
    assert cache.get(token) == b'old'


def test_concurrent_put_and_get_keep_distinct_results():
    cache = ExportCache(max_items=64, max_bytes=1024)

    def roundtrip(n):
        payload = f'result-{n}'.encode()
        token = cache.put(payload)
        assert cache.get(token) == payload
        return token

    with ThreadPoolExecutor(max_workers=8) as pool:
        tokens = list(pool.map(roundtrip, range(40)))
    assert len(set(tokens)) == 40


def test_valid_minimum_capacity_and_empty_bytes():
    cache = ExportCache(ttl=1, max_bytes=1, max_items=1)
    token = cache.put(b'')
    assert cache.get(token) == b''