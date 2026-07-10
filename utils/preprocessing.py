"""
Pipeline preprocessing teks, direplikasi PERSIS dari notebook penelitian
(skripsi_final_fixedd.py — Tahap 4) supaya representasi teks yang dilihat
model di prototype ini identik dengan representasi teks saat training.

Jangan mengubah logika di file ini tanpa menyesuaikan juga notebook
penelitian, karena keduanya harus tetap sinkron.
"""

import re

from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# ------------------------------------------------------------------
# Kata negasi — dipertahankan (tidak dihapus/tidak di-stem beda) karena
# merupakan sinyal penting untuk sentimen (mis. "tidak bagus" berlawanan
# makna dengan "bagus").
# ------------------------------------------------------------------
negation_words = {
    "tidak", "bukan", "belum", "jangan", "tanpa",
    "ga", "gak", "nggak", "enggak", "tak"
}

# Token semantik khusus yang dipertahankan sebagai sinyal fitur.
semantic_tokens = {
    "url", "user",
    "emoji_tertawa", "emoji_senang", "emoji_sedih", "emoji_marah",
    "emoji_suka", "emoji_menangis",
    "tanya", "seru"
}

_stopword_factory = StopWordRemoverFactory()
_sastrawi_stopwords = set(_stopword_factory.get_stop_words())
stop_words = _sastrawi_stopwords - negation_words

_stemmer_factory = StemmerFactory()
stemmer = _stemmer_factory.create_stemmer()

# ------------------------------------------------------------------
# Kamus normalisasi kata tidak baku / slang
# ------------------------------------------------------------------
NORMALIZATION_DICT = {
    "yg": "yang", "dgn": "dengan", "utk": "untuk", "tdk": "tidak",
    "ga": "tidak", "gak": "tidak", "nggak": "tidak", "enggak": "tidak",
    "gk": "tidak", "tak": "tidak", "bgt": "banget", "bangettt": "banget",
    "bangett": "banget", "aja": "saja", "aj": "saja", "dr": "dari",
    "dl": "dulu", "dlu": "dulu", "sdh": "sudah", "udah": "sudah",
    "udh": "sudah", "blm": "belum", "belom": "belum", "sm": "sama",
    "sma": "sama", "tp": "tetapi", "tapi": "tetapi", "krn": "karena",
    "karna": "karena", "klo": "kalau", "kl": "kalau", "kalo": "kalau",
    "dlm": "dalam", "jd": "jadi", "jdi": "jadi", "trs": "terus",
    "trus": "terus", "pdhl": "padahal", "org": "orang", "ppl": "orang",
    "gw": "saya", "gue": "saya", "gua": "saya", "lo": "kamu",
    "lu": "kamu", "loe": "kamu", "km": "kamu", "kmu": "kamu",
    "sy": "saya", "aq": "saya", "aku": "saya", "min": "admin",
    "pemda": "pemerintah daerah", "pemerintahnya": "pemerintah",
    "knp": "kenapa", "sblm": "sebelum", "stlh": "setelah", "bs": "bisa",
    "bsa": "bisa", "hrs": "harus", "harusnya": "harus", "jgn": "jangan",
    "jgnkan": "jangankan", "gitu": "begitu", "gt": "begitu",
    "emg": "memang", "emang": "memang", "skrg": "sekarang",
    "skg": "sekarang", "bnyk": "banyak", "byk": "banyak",
    "gmn": "bagaimana", "gimana": "bagaimana", "knapa": "kenapa",
    "nanya": "bertanya", "makasih": "terima kasih", "mksh": "terima kasih",
    "thx": "terima kasih", "nakes": "tenaga kesehatan",
    "wfh": "kerja dari rumah", "prokes": "protokol kesehatan"
}

# ------------------------------------------------------------------
# Pemetaan emoji/emoticon -> token deskriptif netral (bukan label
# sentimen langsung, supaya kasus sarkasme tidak "dipaksa" positif).
# ------------------------------------------------------------------
EMOTICON_EMOJI_MAP = {
    r":\)+|:-\)+|:d+|:-d+|=\)+": " emoji_senang ",
    r":\(+|:-\(+|:'\(+|=\(+": " emoji_sedih ",
    r"😂|🤣": " emoji_tertawa ",
    r"😊|😁|😄|😃|🙂|👍|💪|🙏": " emoji_senang ",
    r"😭": " emoji_menangis ",
    r"😢|😞|😔|💔": " emoji_sedih ",
    r"😡|😠|👎": " emoji_marah "
}


def case_folding(text):
    """Mengubah teks menjadi huruf kecil."""
    return str(text).lower()


def map_emoticon_and_emoji(text):
    """Memetakan emoji/emoticon menjadi token deskriptif netral."""
    text = str(text)
    for pattern, replacement in EMOTICON_EMOJI_MAP.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


def cleaning_filtering(text):
    """
    Membersihkan teks dengan mempertahankan informasi penting untuk sentimen:
    URL -> 'url', mention -> 'user', hashtag dipertahankan katanya,
    emoji/emoticon -> token deskriptif netral, '!' -> 'seru', '?' -> 'tanya',
    angka dipertahankan (penting untuk konteks PPKM level 1/2/3/4).
    """
    text = str(text)
    text = re.sub(r"http\S+|www\S+|https\S+", " url ", text)
    text = re.sub(r"@\w+", " user ", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"&\w+;", " ", text)
    text = map_emoticon_and_emoji(text)
    text = re.sub(r"!+", " seru ", text)
    text = re.sub(r"\?+", " tanya ", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenizing(text):
    """Memecah teks menjadi token kata."""
    return str(text).split()


def reduce_repeated_characters(word):
    """Mengurangi huruf berulang berlebihan tanpa mengubah angka. Contoh: baguuuus -> bagus."""
    word = str(word)
    return re.sub(r"([a-zA-Z])\1{2,}", r"\1", word)


def normalization(tokens):
    """Menormalkan kata tidak baku, slang, dan singkatan."""
    normalized_tokens = []
    for token in tokens:
        token = reduce_repeated_characters(token)
        token = NORMALIZATION_DICT.get(token, token)
        normalized_tokens.extend(token.split())
    return normalized_tokens


def stopword_removal(tokens):
    """Stopword removal Sastrawi, dengan negasi & token semantik dikecualikan."""
    return [
        token for token in tokens
        if token not in stop_words or token in negation_words or token in semantic_tokens
    ]


def stemming(tokens):
    """Stemming Sastrawi, dengan negasi & token semantik dikecualikan."""
    stemmed_tokens = []
    for token in tokens:
        if token in negation_words or token in semantic_tokens:
            stemmed_tokens.append(token)
        else:
            stemmed_tokens.append(stemmer.stem(token))
    return stemmed_tokens


def preprocess_pipeline(text):
    """
    Pipeline preprocessing LENGKAP (identik untuk LSTM, GRU, IndoBERT).
    Mengembalikan dict berisi hasil setiap tahap, dipakai juga untuk
    visualisasi pipeline preprocessing di halaman Analisis Sentimen.
    """
    text_casefolded = case_folding(text)
    text_cleaned = cleaning_filtering(text_casefolded)

    tokens = tokenizing(text_cleaned)
    tokens_normalized = normalization(tokens)

    tokens_no_stopword = stopword_removal(tokens_normalized)
    tokens_stemmed = stemming(tokens_no_stopword)

    text_preprocessed = " ".join(tokens_stemmed)

    return {
        "text_raw": str(text),
        "text_casefolded": text_casefolded,
        "text_cleaned": text_cleaned,
        "tokens": tokens,
        "tokens_normalized": tokens_normalized,
        "tokens_no_stopword": tokens_no_stopword,
        "tokens_stemmed": tokens_stemmed,
        "text_preprocessed": text_preprocessed,
    }


def prepare_noisy_text_for_model(text):
    """
    Pipeline RINGAN khusus teks noisy (dipakai pada Simulasi Robustness).
    Hanya case folding + cleaning_filtering (tanpa normalisasi, stopword
    removal, atau stemming) agar noise yang sedang diuji (typo, slang,
    singkatan, huruf berulang, campuran bahasa) tidak ikut ternetralkan
    sebelum sampai ke model — identik dengan notebook penelitian.
    """
    text_casefolded = case_folding(text)
    text_cleaned = cleaning_filtering(text_casefolded)
    tokens = tokenizing(text_cleaned)
    return " ".join(tokens)
