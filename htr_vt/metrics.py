"""Character and word error rates, computed over a whole corpus (total edits / total reference length)."""
import re

import editdistance

_PUNCT = re.compile(r'([\[\]{}/()"\'&+*=<>?.;:,!\-—_€#%°])')


def words(text):
    """Word tokens for WER; punctuation marks count as separate words."""
    return re.sub(r'([ \n])+', ' ', _PUNCT.sub(r' \1 ', text)).strip().split(' ')


def char_errors(pred, ref):
    return editdistance.eval(pred, ref)


def word_errors(pred, ref):
    return editdistance.eval(words(pred), words(ref))


def cer(preds, refs):
    return sum(map(char_errors, preds, refs)) / max(sum(len(r) for r in refs), 1)


def wer(preds, refs):
    return sum(map(word_errors, preds, refs)) / max(sum(len(words(r)) for r in refs), 1)


def oov_rate(refs, charset):
    """Share of reference characters the model cannot output at all."""
    chars = ''.join(refs)
    allowed = set(charset)
    return sum(c not in allowed for c in chars) / max(len(chars), 1)
