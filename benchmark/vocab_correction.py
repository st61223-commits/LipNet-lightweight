import difflib

COMMANDS = ['bin', 'lay', 'place', 'set']
COLORS   = ['blue', 'green', 'red', 'white']
PREPS    = ['at', 'by', 'in', 'with']
DIGITS   = ['zero', 'one', 'two', 'three', 'four',
            'five', 'six', 'seven', 'eight', 'nine']
ADVERBS  = ['again', 'now', 'please', 'soon']

def _closest(word: str, candidates: list) -> str:
    if word in candidates:
        return word
    best = difflib.get_close_matches(word.lower(), candidates, n=1, cutoff=0.4)
    return best[0] if best else word

def correct_sentence(raw: str) -> str:
    words = [w for w in raw.strip().split() if w]

    if len(words) < 4:
        return raw

    corrected = []
    vocab_map = [COMMANDS, COLORS, PREPS, DIGITS, ADVERBS]

    for i, vocab in enumerate(vocab_map):
        if i < len(words):
            corrected.append(_closest(words[i], vocab))

    return ' '.join(corrected)
