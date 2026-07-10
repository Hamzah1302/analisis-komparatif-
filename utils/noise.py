"""
Fungsi simulasi noisy text, direplikasi PERSIS dari notebook penelitian
(skripsi_final_fixedd.py — Tahap 13) supaya jenis & intensitas noise pada
prototype identik dengan yang dipakai saat evaluasi robustness.
"""

import random
import re

SLANG_MAP = {
    "tidak": "ga", "bukan": "bkn", "saya": "gw", "aku": "gw",
    "kamu": "lu", "sangat": "bgt", "sekali": "bgt", "bagus": "mantul",
    "buruk": "jelek", "kesal": "bt", "bingung": "bingungin", "setuju": "stuju",
}

ABBREVIATION_MAP = {
    "yang": "yg", "dengan": "dgn", "untuk": "utk", "karena": "krn",
    "dari": "dr", "sudah": "sdh", "belum": "blm", "dalam": "dlm",
    "tetapi": "tp", "kalau": "klo", "pemerintah": "pmrntah",
    "kebijakan": "kbjkn", "masyarakat": "msyrkt",
}

MIXED_LANGUAGE_MAP = {
    "baik": "good", "buruk": "bad", "setuju": "agree", "tidak": "not",
    "aman": "safe", "cepat": "fast", "lambat": "slow", "mudah": "easy",
    "sulit": "hard", "kebijakan": "policy", "pemerintah": "government",
    "masyarakat": "public",
}


def replace_words_by_map(text, replacement_map, replacement_probability=0.35):
    """Mengganti kata tertentu berdasarkan kamus dengan probabilitas tertentu."""
    words = str(text).split()
    new_words = []
    for word in words:
        clean_word = re.sub(r"[^a-zA-Z]", "", word.lower())
        if clean_word in replacement_map and random.random() < replacement_probability:
            new_words.append(replacement_map[clean_word])
        else:
            new_words.append(word)
    return " ".join(new_words)


def add_typo_to_word(word):
    """Membuat typo sederhana: menukar dua huruf bersebelahan, atau menghapus satu huruf."""
    if len(word) <= 4:
        return word
    word_chars = list(word)
    operation = random.choice(["swap", "delete"])
    if operation == "swap":
        idx = random.randint(1, len(word_chars) - 2)
        word_chars[idx], word_chars[idx + 1] = word_chars[idx + 1], word_chars[idx]
        return "".join(word_chars)
    if operation == "delete":
        idx = random.randint(1, len(word_chars) - 2)
        del word_chars[idx]
        return "".join(word_chars)
    return word


def inject_typo(text, typo_probability=0.15):
    """Menambahkan typo pada sebagian kata."""
    words = str(text).split()
    new_words = []
    for word in words:
        if random.random() < typo_probability:
            new_words.append(add_typo_to_word(word))
        else:
            new_words.append(word)
    return " ".join(new_words)


def repeat_random_character(word):
    """Membuat huruf berulang pada satu kata. Contoh: bagus -> baguuus."""
    if len(word) <= 3:
        return word
    idx = random.randint(1, len(word) - 2)
    repeat_count = random.randint(2, 4)
    return word[:idx] + word[idx] * repeat_count + word[idx + 1:]


def inject_repeated_letters(text, repeat_probability=0.15):
    """Menambahkan huruf berulang pada sebagian kata."""
    words = str(text).split()
    new_words = []
    for word in words:
        if random.random() < repeat_probability:
            new_words.append(repeat_random_character(word))
        else:
            new_words.append(word)
    return " ".join(new_words)


def inject_slang(text):
    return replace_words_by_map(text, SLANG_MAP, replacement_probability=0.40)


def inject_abbreviation(text):
    return replace_words_by_map(text, ABBREVIATION_MAP, replacement_probability=0.40)


def inject_mixed_language(text):
    return replace_words_by_map(text, MIXED_LANGUAGE_MAP, replacement_probability=0.25)


def inject_combined_noise(text):
    """Noise gabungan: slang + singkatan tidak baku + typo + huruf berulang + campuran bahasa."""
    noisy = str(text)
    noisy = inject_slang(noisy)
    noisy = inject_abbreviation(noisy)
    noisy = inject_typo(noisy, typo_probability=0.10)
    noisy = inject_repeated_letters(noisy, repeat_probability=0.10)
    noisy = inject_mixed_language(noisy)
    return noisy


NOISE_FUNCTIONS = {
    "none": lambda text: str(text),
    "typo": lambda text: inject_typo(text),
    "slang": lambda text: inject_slang(text),
    "mixed_language": lambda text: inject_mixed_language(text),
    "repeated_letters": lambda text: inject_repeated_letters(text),
    "abbreviation": lambda text: inject_abbreviation(text),
    "combined": lambda text: inject_combined_noise(text),
}


def apply_noise(text, noise_key, seed=None):
    """Menerapkan satu jenis noise berdasarkan key pada config.NOISE_TYPE_OPTIONS."""
    if seed is not None:
        random.seed(seed)
    noise_fn = NOISE_FUNCTIONS.get(noise_key, NOISE_FUNCTIONS["none"])
    return noise_fn(text)
