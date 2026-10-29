"""Serbian script handling.

Serbian is written in Cyrillic and Latin with a one-to-one mapping (three Latin
digraphs: lj, nj, dž). The Serbian language models we use score Latin far
better than Cyrillic (JeRTeh Vrabac: 100% vs 29% on our swap test), so text is
transliterated to Latin before scoring.
"""

CYR = "АБВГДЂЕЖЗИЈКЛЉМНЊОПРСТЋУФХЦЧЏШабвгдђежзијклљмнњопрстћуфхцчџш"
LAT = ["A", "B", "V", "G", "D", "Đ", "E", "Ž", "Z", "I", "J", "K", "L", "Lj", "M", "N", "Nj", "O", "P",
       "R", "S", "T", "Ć", "U", "F", "H", "C", "Č", "Dž", "Š",
       "a", "b", "v", "g", "d", "đ", "e", "ž", "z", "i", "j", "k", "l", "lj", "m", "n", "nj", "o", "p",
       "r", "s", "t", "ć", "u", "f", "h", "c", "č", "dž", "š"]
_TO_LATIN = {ord(c): l for c, l in zip(CYR, LAT)}


def to_latin(text: str) -> str:
    return text.translate(_TO_LATIN)


def is_cyrillic(text: str) -> bool:
    cyr = sum("Ѐ" <= c <= "ӿ" for c in text)
    lat = sum(c.isascii() and c.isalpha() for c in text)
    return cyr > lat
