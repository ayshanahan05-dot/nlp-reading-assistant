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
    # We want any word that is simpler or more common
    max_score = original_zipf 

    for alt_name in candidates:
        if alt_name.lower() == word.lower() or " " in alt_name:
            continue
            
        alt_zipf = zipf_frequency(alt_name, 'en')
        alt_len = len(alt_name)
        
        # THE "MUST FIND SOMETHING" LOGIC:
        # We pick it if it's more frequent OR if it's shorter and at least 'okay' frequency
        if alt_zipf > max_score or (alt_len < len(word) and alt_zipf > 2.5):
            # Only update if this is the 'best' one we've seen so far
            if alt_zipf >= max_score:
                max_score = alt_zipf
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

