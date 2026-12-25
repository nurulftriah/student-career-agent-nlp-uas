"""Pre-processing, sama persis dengan yang dipakai saat melatih model."""
import re
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

BOILER = {"education", "details", "skill", "company", "description", "exprience", "experience", "months", "month", "year", "years",
          "less", "than", "1", "project", "responsibilities", "ltd", "pvt", "limited", "maharashtra", "mumbai", "pune", "india"}
STOP = set(ENGLISH_STOP_WORDS) | BOILER
_ps = PorterStemmer(); _cache = {}

def case_folding(t): return t.lower()
def cleaning(t):
    t = t.encode("ascii", "ignore").decode()
    t = re.sub(r"https?://\S+|www\.\S+|\S+@\S+", " ", t)
    t = re.sub(r"[^a-z\s\+\#\.]", " ", t)
    t = re.sub(r"\.(?![a-z])", " ", t)
    return re.sub(r"\s+", " ", t).strip()
def tokenize(t): return t.split()
def remove_stop(tk): return [w for w in tk if w not in STOP and (len(w) > 1 or w == "r")]
def stem(tk):
    out = []
    for w in tk:
        if any(c in w for c in "+#."):  # c++, c#, node.js tidak di-stem
            out.append(w); continue
        if w not in _cache: _cache[w] = _ps.stem(w)
        out.append(_cache[w])
    return out
def process(text):
    """teks mentah -> list token (setelah semua tahap)"""
    return stem(remove_stop(tokenize(cleaning(case_folding(text)))))
