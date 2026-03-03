from nlp_pipeline import *
import logging

logging.basicConfig(level=logging.ERROR)

word = 'imperative'
sentence = 'It is imperative that we carefully examine the data-based evidence before forming any explicit conclusion'

tokens = word_tokenize(sentence)
pos_tags = nltk.pos_tag(tokens)

target_pos = None
for token, tag in pos_tags:
    if token.lower() == word.lower():
        target_pos = get_wordnet_pos(tag)
        break

print("TARGET POS:", target_pos)
synset = lesk(tokens, word, pos=target_pos)

if not synset:
    synsets = wordnet.synsets(word, pos=target_pos)
    if not synsets:
        synsets = wordnet.synsets(word)
    synset = synsets[0]

print("SYNSET:", synset)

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

print("CANDIDATES:", candidates)

BAD_SYNONYMS = {"expressed", "classic", "standard", "determinate"}

best_alt = None
best_score = float("-inf")

for alt_name in candidates:
    if alt_name.lower() == word.lower() or " " in alt_name or alt_name.lower() in BAD_SYNONYMS:
        continue

    # Optional POS enforcement
    if target_pos:
        alt_synsets = wordnet.synsets(alt_name, pos=target_pos)
        if not alt_synsets:
            print(f"Skipping {alt_name} due to missing pos {target_pos}")
            continue

    alt_zipf = zipf_frequency(alt_name, "en")
    alt_len = len(alt_name)

    if alt_zipf < 3.5:
        print(f"Skipping {alt_name} due to alt_zipf < 3.5 ({alt_zipf})")
        continue

    score = alt_zipf + (0.2 * (len(word) - alt_len))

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

    score += (max_sim * 2.5)

    def_score = _definition_simplicity_score(alt_name)
    if def_score < -0.3:
        print(f"Skipping {alt_name} due to def_score < -0.3 ({def_score})")
        continue

    score += def_score

    is_simpler = alt_zipf > original_zipf + 0.5
    is_shorter = alt_len < len(word) and alt_zipf > original_zipf - 0.2

    if max_sim < 0.3 and target_pos:
        print(f"Skipping {alt_name} due to max_sim < 0.3 ({max_sim})")
        continue

    print(f"EVALUATING {alt_name}: zipf={alt_zipf}, score={score}, is_simpler={is_simpler}, is_shorter={is_shorter}")
    if (is_simpler or is_shorter) and score > best_score:
        best_score = score
        best_alt = alt_name

print("BEST ALT:", best_alt)
