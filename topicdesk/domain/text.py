import re
import unicodedata
from threading import local

import snowballstemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

WORDS = re.compile(r"[а-яa-z]{3,}")
CYRILLIC = re.compile(r"[а-я]")
LATIN = re.compile(r"[a-z]")
MAX_TERMS_PER_DOCUMENT = 10_000
RUSSIAN_STOP_WORDS = frozenset("""
    без более больше был была были было быть вам вами вас весь ведь во вот все всего всех вы где да даже
    для до друг друга его едва ее если есть еще же за зачем здесь из или им ими их как какая какие какой кем
    когда кого кому которая которые который кто куда ли либо лишь мне мною мог могла можно может мои мой моя
    мы на над нам нами нас наш не него нее ней нет ни них но о об один она они оно от по под пока после потому
    почему при про пусть раз сам сама сами свое своей свои себе себя сего сейчас слишком со совсем так также
    там твой те тебя тем теперь то того тоже той только том тот тут ты у уж уже хотя чем через что чтобы чья
    эта эти этим это этой этом этот я тому такое таким такая таких очень именно меня тебе
    перед среди между снова затем иногда каждый несколько такие чаще своих самой
""".split())
STOP_WORDS = ENGLISH_STOP_WORDS | RUSSIAN_STOP_WORDS
_stemmer_state = local()


def terms(text: str) -> list[tuple[str, str]]:
    """Return (stem, surface form) pairs from normalized Russian and English text."""
    if not hasattr(_stemmer_state, "ru"):
        _stemmer_state.ru = snowballstemmer.stemmer("russian")
        _stemmer_state.en = snowballstemmer.stemmer("english")
    normalized = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    result = []
    for match in WORDS.finditer(normalized):
        word = match.group()
        if word in STOP_WORDS or len(word) > 40:
            continue
        has_ru = bool(CYRILLIC.search(word))
        if has_ru and LATIN.search(word):
            continue
        stemmer = _stemmer_state.ru if has_ru else _stemmer_state.en
        result.append((stemmer.stemWord(word), word))
        if len(result) == MAX_TERMS_PER_DOCUMENT:
            break
    return result


def prepare(text: str) -> str:
    return " ".join(stem for stem, _ in terms(text))