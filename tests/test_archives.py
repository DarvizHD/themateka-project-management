from io import BytesIO
import stat
from zipfile import ZIP_STORED, ZipFile, ZipInfo

import pytest

from topicdesk.archives import MAX_TEXT, MAX_TOTAL, MAX_UPLOAD, read_archive, write_archive
from topicdesk.errors import UserError


def test_read_transcodes_for_inference_but_keeps_original_bytes():
    cp = 'Русский текст: разные слова.'.encode('cp1251')
    utf16 = 'Второй текст.'.encode('utf-16')
    corpus = read_archive(write_archive([
        ('Папка\\один.TXT', cp), ('два.md', utf16), ('three.md', b'\xef\xbb\xbfEnglish text'),
        ('empty.txt', b' \n'), ('wrong.txt', b'\x00\x01binary'), ('image.png', b'png'),
        ('__MACOSX/metadata.txt', b'ignored'), ('nested/', b''),
    ]))
    by_name = {doc.name: doc for doc in corpus.documents}
    assert by_name['Папка/один.TXT'].text == 'Русский текст: разные слова.'
    assert by_name['Папка/один.TXT'].raw == cp
    assert by_name['два.md'].raw == utf16
    assert by_name['three.md'].text == 'English text'
    assert corpus.summary()['encodings'] == {'Windows-1251': 1, 'UTF-16': 1, 'UTF-8': 1}
    assert corpus.skipped == {'empty': 1, 'encoding': 1, 'unsupported': 2}


@pytest.mark.parametrize('bad_name', ['../file.txt', '/file.txt', 'C:\\file.txt', 'a/../file.txt',
                                     'a//file.txt', 'a/./file.txt', 'NUL.txt', 'file?.txt', 'a /file.txt'])
def test_invalid_file_paths_are_rejected(bad_name):
    with pytest.raises(UserError, match='путь'):
        read_archive(write_archive([(bad_name, b'Text')]))


def test_case_insensitive_duplicate_paths_are_rejected():
    with pytest.raises(UserError, match='повторяющиеся'):
        read_archive(write_archive([('other/Doc.TXT', b'one'), ('Other/doc.txt', b'two')]))


def test_file_directory_conflict_is_rejected():
    with pytest.raises(UserError, match='совпадает с папкой'):
        read_archive(write_archive([('file.txt', b'one'), ('FILE.TXT/other.txt', b'two')]))


def test_symlink_is_rejected():
    raw = BytesIO()
    with ZipFile(raw, 'w') as archive:
        member = ZipInfo('link.txt')
        member.create_system = 3
        member.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(member, 'target.txt')
    with pytest.raises(UserError, match='символические'):
        read_archive(raw.getvalue())


@pytest.mark.parametrize('test_case', ['upload', 'single', 'total', 'docs', 'entries'])
def test_limits(test_case):
    if test_case == 'upload':
        payload = b' ' * (MAX_UPLOAD + 1)
    else:
        items = {
            'single': lambda: [('large.txt', b'a' * (MAX_TEXT + 1))],
            'total': lambda: [(f'{i}.txt', b'a' * MAX_TEXT) for i in range(MAX_TOTAL // MAX_TEXT + 1)],
            'docs': lambda: [(f'{i}.txt', b'a') for i in range(201)],
            'entries': lambda: [(f'{i}/', b'') for i in range(401)],
        }
        payload = write_archive(items[test_case]())
    with pytest.raises(UserError) as error:
        read_archive(payload)
    assert error.value.status == 413


@pytest.mark.parametrize('payload', [b'bad', write_archive([]), write_archive([('ignored.pdf', b'data')])])
def test_invalid_or_empty_input(payload):
    with pytest.raises(UserError) as error:
        read_archive(payload)
    assert error.value.status == 422


def test_crc_mismatch_reports_readable_error():
    data = BytesIO()
    with ZipFile(data, 'w', compression=ZIP_STORED) as archive:
        archive.writestr('story.txt', b'unique contents to verify')
    payload = data.getvalue().replace(b'unique contents', b'broken contents')
    with pytest.raises(UserError, match='прочитать ZIP'):
        read_archive(payload)