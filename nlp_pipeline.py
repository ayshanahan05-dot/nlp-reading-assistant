import re
from typing import Optional

import nltk
from nltk.corpus import wordnet
from nltk.wsd import lesk
from nltk.tokenize import word_tokenize
from wordfreq import zipf_frequency
import textstat
from utils import get_syllable_breakdown, is_difficult

# Crucial downloads for the error you had
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("wordnet")
nltk.download("averaged_perceptron_tagger")
nltk.download("averaged_perceptron_tagger_eng")


# Words in a synonym's definition that suggest it is actually simpler (bonus)
_SIMPLICITY_KEYWORDS = frozenset(
    "simple clear easy plain obvious basic common familiar direct straightforward "
    "understand readable accessible".split()
)
# Words in a synonym's definition that suggest it is still complex or wrong sense (penalty / reject)
_COMPLEXITY_KEYWORDS = frozenset(
    "complex difficult profound depth abstract obscure complicated subtle "
    "sophisticated nuanced intricate enigmatic".split()
)


def _definition_simplicity_score(word: str) -> float:
    """
    Score how much a word's WordNet definition suggests 'simplicity' vs 'complexity'.
    Returns a small bonus (>0), penalty (<0), or 0. Used to prefer better synonyms.
    """
    synsets = wordnet.synsets(word)
    if not synsets:
        return 0.0
    definition = " ".join(s.definition().lower() for s in synsets[:2])
    score = 0.0
    for w in _SIMPLICITY_KEYWORDS:
        if w in definition:
            score += 0.3
    for w in _COMPLEXITY_KEYWORDS:
        if w in definition:
            score -= 0.5
    return score


def get_wordnet_pos(treebank_tag):
    """Map POS tag to first character used by WordNet"""
    if treebank_tag.startswith('J'):
        return wordnet.ADJ
    elif treebank_tag.startswith('V'):
        return wordnet.VERB
    elif treebank_tag.startswith('N'):
        return wordnet.NOUN
    elif treebank_tag.startswith('R'):
        return wordnet.ADV
    else:
        return None


def get_best_synonym(word, sentence):
    tokens = word_tokenize(sentence)
    pos_tags = nltk.pos_tag(tokens)
    
    target_pos = None
    for token, tag in pos_tags:
        if token.lower() == word.lower():
            target_pos = get_wordnet_pos(tag)
            break
            
    synset = lesk(tokens, word, pos=target_pos)
    
    if not synset:
        synsets = wordnet.synsets(word, pos=target_pos)
        if not synsets:
            synsets = wordnet.synsets(word)
        if not synsets:
            return None
        synset = synsets[0]

    original_zipf = zipf_frequency(word, "en")
    candidates = set()

    for lemma in synset.lemmas():
        candidates.add(lemma.name().replace('_', ' '))
        
    for similar in synset.similar_tos():
        for lemma in similar.lemmas():
            candidates.add(lemma.name().replace('_', ' '))
            
    for attr in synset.attributes():
        for lemma in attr.lemmas():
            candidates.add(lemma.name().replace('_', ' '))

    best_alt = None
    best_score = float("-inf")

    # Hardcoded exclusions for known bad WordNet synonyms that pass other checks
    BAD_SYNONYMS = {"expressed", "classic", "standard", "determinate"}

    for alt_name in candidates:
        if alt_name.lower() == word.lower() or " " in alt_name or alt_name.lower() in BAD_SYNONYMS:
            continue
            
        # Optional POS enforcement: if target_pos is known, try to ensure the candidate can act as that POS
        if target_pos:
            alt_synsets = wordnet.synsets(alt_name, pos=target_pos)
            if not alt_synsets:
                continue

        alt_zipf = zipf_frequency(alt_name, "en")
        alt_len = len(alt_name)

        # Strict filtering to avoid replacing common words with obscure ones
        if alt_zipf < 3.5:
            continue

        # Score based on frequency and length
        score = alt_zipf + (0.2 * (len(word) - alt_len))

        # Check semantic similarity using Wu-Palmer
        # We find the best similarity between the original synset and the candidate's synsets
        max_sim = 0.0
        if target_pos:
            alt_synsets = wordnet.synsets(alt_name, pos=target_pos)
        else:
            alt_synsets = wordnet.synsets(alt_name)
            
        for a_syn in alt_synsets:
            try:
                sim = synset.wup_similarity(a_syn)
                if sim and sim > max_sim:
                    max_sim = sim
            except:
                pass
                
        # WordNet adjectives often have terrible similarity scores (0.3 - 0.5) doing wup_similarity
        # So we use it as a bonus, not a strict veto
        score += (max_sim * 2.5)  # reward identical or very close meanings aggressively

        # Use definition to prefer synonyms that mean "simpler" and reject wrong senses
        def_score = _definition_simplicity_score(alt_name)
        if def_score < -0.3:
            continue  # Skip synonyms that sound complex
        score += def_score

        # A valid substitute must be significantly more common, OR much shorter and still common
        is_simpler = alt_zipf > original_zipf + 0.5  # Stricter frequency jump required
        is_shorter = alt_len < len(word) and alt_zipf > original_zipf - 0.2

        # A very low max_sim usually indicates a totally different sense of a word (e.g. expressed = squeezed out vs definitive = clear cut)
        if max_sim < 0.3 and target_pos:
             continue # If we actually have a POS and it's horribly unrelated, skip

        if (is_simpler or is_shorter) and score > best_score:
            best_score = score
            best_alt = alt_name

    if best_alt and word[0].isupper():
        best_alt = best_alt.capitalize()

    return best_alt


def get_word_info(word: str) -> dict:
    """
    Return basic information about a word for tooltips.

    Includes definition, one example sentence (if available),
    and syllable breakdown.
    """
    info = {
        "definition": "",
        "example": "",
        "syllables": get_syllable_breakdown(word),
    }

    synsets = wordnet.synsets(word)
    if not synsets:
        return info

    # Use the first synset as a simple default
    syn = synsets[0]
    info["definition"] = syn.definition()

    for s in synsets:
        examples = s.examples()
        if examples:
            info["example"] = examples[0]
            break

    return info


def analyze_text(text):
    sentences = nltk.sent_tokenize(text)
    difficult_words = []
    suggestions_dict = {}

    for sent in sentences:
        words = word_tokenize(sent)
        for word in words:
            if word.isalpha() and is_difficult(word):
                difficult_words.append(word)
                suggestion = get_best_synonym(word, sent)
                if suggestion:
                    suggestions_dict[word] = [suggestion]

    # Return unique words only
    return list(set(difficult_words)), suggestions_dict


# Phrase-level fixes so we get "most of" not "the most of"
PHRASE_SIMPLIFICATIONS = [
    (r"\bthe majority of\b", "most of", re.IGNORECASE),
]

def replace_difficult_words(text: str, suggestions_dict: dict) -> str:
    """Replace difficult words with simpler synonyms (word-boundary safe)."""
    result = text
    for pattern, repl, flags in PHRASE_SIMPLIFICATIONS:
        result = re.sub(pattern, repl, result, flags=flags)
    for word, suggestions in suggestions_dict.items():
        if not suggestions:
            continue
        replacement = suggestions[0]
        # Replace whole words only, preserve case of first letter if original was capitalized
        pattern = re.compile(r"\b" + re.escape(word) + r"\b", re.IGNORECASE)
        result = pattern.sub(
            lambda m: replacement.capitalize() if m.group(0)[0].isupper() else replacement,
            result,
        )
    return result


def simplify_with_transformer(
    text: str,
    model_id: Optional[str] = None,
    passes: int = 2,
    hybrid: bool = True,
) -> str:
    """
    Simplify text: transformer first, then replace any remaining difficult words
    with simpler synonyms (hybrid=True, default) for stronger simplification.
    """
    from simplifier import simplify_text

    simplified = simplify_text(
        text,
        model_id=model_id or "eilamc14/bart-base-text-simplification",
        passes=passes,
    )
    if hybrid:
        _, suggestions_dict = analyze_text(simplified)
        simplified = replace_difficult_words(simplified, suggestions_dict)
    return simplified

