import os
from pathlib import Path
import socket
from threading import Thread
from time import monotonic, sleep
from zipfile import ZipFile

from playwright.sync_api import expect, sync_playwright
import pytest
import uvicorn

from topicdesk.api import create_app
from topicdesk.archives import write_archive

pytestmark = pytest.mark.browser


@pytest.fixture(scope='module')
def browser():
    with sync_playwright() as playwright:
        executable = os.getenv('TOPICDESK_BROWSER') or None
        instance = playwright.chromium.launch(headless=True, executable_path=executable)
        try:
            yield instance
        finally:
            instance.close()


@pytest.fixture
def server(tmp_path):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(create_app(tmp_path / 'model.npz'), log_level='error', ws='none'))
    thread = Thread(target=server.run, kwargs={'sockets': [sock]}, daemon=True)
    thread.start()
    try:
        deadline = monotonic() + 10
        while not server.started and thread.is_alive() and monotonic() < deadline:
            sleep(0.02)
        assert server.started
        yield f'http://127.0.0.1:{port}'
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        sock.close()
        assert not thread.is_alive()


@pytest.fixture
def page(browser, server):
    context = browser.new_context(accept_downloads=True)
    page = context.new_page()
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    try:
        page.goto(server)
        yield page
        assert not errors
    finally:
        context.close()


def upload(name, payload):
    return {'name': name, 'mimeType': 'application/zip', 'buffer': payload}


def test_demo_filter_and_download(page):
    expect(page.locator('#model-preview')).to_contain_text('Стартовая модель')
    expect(page.locator('#sort-submit')).to_be_disabled()
    page.get_by_role('button', name='Попробовать пример').click()
    expect(page.get_by_role('heading', name='Результаты сортировки')).to_be_focused()
    expect(page.locator('#result-rows tr')).to_have_count(9)
    expect(page.locator('#distribution .bar-row')).to_have_count(5)
    page.get_by_label('Фильтр по теме').select_option('unknown')
    expect(page.locator('#result-rows tr')).to_have_count(1)
    expect(page.locator('#result-rows tr')).to_contain_text('заметка.txt')
    with page.expect_download() as downloaded:
        page.get_by_role('button', name='Скачать ZIP').click()
    download = downloaded.value
    assert download.suggested_filename == 'themateka-result.zip'
    with ZipFile(download.path()) as archive:
        assert archive.testzip() is None and len(archive.namelist()) == 10
        assert '00-без-темы/разное/заметка.txt' in archive.namelist()


def test_layout_fits_desktop_tablet_and_narrow_phone(page):
    for width in (1440, 768, 320):
        page.set_viewport_size({'width': width, 'height': 900})
        page.locator('[data-view="sort"]').click()
        expect(page.locator('#sort-heading')).to_be_visible()
        assert page.locator('#sort-view .hero-art').evaluate('image => image.complete && image.naturalWidth > 0')
        assert page.evaluate('document.documentElement.scrollWidth === innerWidth')
        page.locator('[data-view="train"]').click()
        expect(page.locator('#train-heading')).to_be_visible()
        assert page.evaluate('document.documentElement.scrollWidth === innerWidth')


def test_mobile_drop_and_validation(page):
    page.set_viewport_size({'width': 360, 'height': 820})
    page.locator('#sort-file').set_input_files(upload('wrong.txt', b'123'))
    expect(page.locator('#sort-status')).to_contain_text('расширением .zip')
    expect(page.locator('#sort-submit')).to_be_disabled()

    page.locator('#sort-file').set_input_files(upload('broken.zip', b'invalid payload'))
    page.locator('#sort-submit').click()
    expect(page.locator('#sort-status')).to_contain_text('Не удалось открыть ZIP')
    expect(page.locator('#sort-submit')).to_be_enabled()

    archive = write_archive([('note.txt', b'Completely unknown English vocabulary')])
    transfer = page.evaluate_handle('''bytes => {
      const transfer = new DataTransfer();
      transfer.items.add(new File([new Uint8Array(bytes)], 'drop-' + 'a'.repeat(120) + '.zip', {type:'application/zip'}));
      return transfer;
    }''', list(archive))
    page.locator('#sort-drop').dispatch_event('drop', {'dataTransfer': transfer})
    expect(page.locator('#sort-selection')).to_contain_text('drop-')
    page.locator('#sort-submit').click()
    expect(page.locator('#result-rows tr')).to_have_count(1)
    assert page.evaluate('document.documentElement.scrollWidth === innerWidth')
    page.get_by_role('button', name='Убрать выбранный архив').click()
    expect(page.locator('#results')).to_be_hidden()


def test_inspect_train_and_reset(page):
    page.get_by_role('link', name='Обучение', exact=True).click()
    expect(page.get_by_role('link', name='Обучение', exact=True)).to_have_attribute('aria-current', 'page')
    with page.expect_download() as downloaded:
        page.get_by_role('link', name='Скачать пример корпуса').click()
    path = downloaded.value.path()
    with ZipFile(path) as archive:
        assert len(archive.namelist()) == 24

    page.locator('#train-file').set_input_files(upload('corpus.zip', Path(path).read_bytes()))
    page.get_by_role('button', name='Проверить корпус').click()
    expect(page.locator('#prepare-title')).to_be_focused()
    expect(page.locator('#corpus-stats .stat strong').nth(1)).to_have_text('24')
    page.get_by_label('Количество тем').fill('3')
    page.get_by_role('button', name='Обучить модель').click()
    expect(page.locator('#fit-status')).to_contain_text('Модель обучена, сохранена')
    expect(page.locator('#model-details .topic-list li')).to_have_count(3)
    page.get_by_role('link', name='Сортировка', exact=True).click()
    expect(page.locator('#model-preview')).to_contain_text('Своя модель')

    # Reload uses the active model from the API, not the browser's in-memory state.
    page.reload()
    expect(page.locator('#model-preview')).to_contain_text('Своя модель')
    page.get_by_role('link', name='Обучение', exact=True).click()
    page.get_by_role('button', name='Вернуть стартовую модель').click()
    page.get_by_role('button', name='Отмена').click()
    expect(page.locator('#model-details')).to_contain_text('Своя модель')
    page.get_by_role('button', name='Вернуть стартовую модель').click()
    page.get_by_role('button', name='Заменить').click()
    expect(page.locator('#reset-status')).to_contain_text('Стартовая модель восстановлена')
    expect(page.locator('#model-details .topic-list li')).to_have_count(4)


def test_demo_network_error_allows_successful_retry(page):
    page.route('**/api/examples/sort.zip', lambda route: route.abort('failed'))
    page.get_by_role('button', name='Попробовать пример').click()
    expect(page.locator('#sort-status')).to_be_visible()
    expect(page.get_by_role('button', name='Попробовать пример')).to_be_enabled()
    expect(page.locator('#results')).to_be_hidden()
    page.unroute('**/api/examples/sort.zip')
    page.get_by_role('button', name='Попробовать пример').click()
    expect(page.locator('#result-rows tr')).to_have_count(9)
    expect(page.locator('#sort-status')).to_be_hidden()