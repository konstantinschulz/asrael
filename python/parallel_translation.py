"""
English translations of PROIEL noun tokens from the word-aligned Latin-English parallel texts of the Perseus Dynamic
Lexicon (github.com/PerseusDL/dynamic-lexicon, data/auto-aligned-parallel-txts/latinParallelText; sentence alignment
with Moore's aligner, word alignment with GIZA++, see Bamman & Crane 2009, DHQ 3.1). The translator's choice of an
English word is used as evidence for the sense of a Latin token: a synset of the Latin lemma is selected if one of
its English lemma names matches the aligned English word(s).

PROIEL tokens are mapped onto the parallel text by their word forms: a PROIEL token is matched to the position of a
word sequence (n-gram) that occurs exactly once in the parallel text.
"""
import os
import re
import xml.etree.ElementTree as ElementTree
from collections import Counter, defaultdict

from latin_dictionary import get_noun_base_forms

parallel_text_dir: str = os.path.join(os.path.abspath(".."), "data", "dynamic_lexicon")
# PROIEL file name (without .conllu) -> Dynamic Lexicon file; the other PROIEL texts are not in the Dynamic Lexicon
parallel_file_by_proiel_text: dict[str, str] = {
    "caes-gal": "Perseus-text-1999.02.0002.xml",  # Caesar, De bello Gallico
    "cic-att": "Perseus-text-1999.02.0008.xml",  # Cicero, Epistulae ad Atticum
    "latin-nt": "Perseus-text-1999.02.0060.xml",  # Vulgate (English: World English Bible)
}
anchor_length: int = 4
# PROIEL splits these enclitics off, the Dynamic Lexicon keeps them attached to the preceding word
enclitic_forms: set[str] = {"que", "ve"}


class TranslationStatus:
    matched: str = "matched"  # at least one synset of the lemma matches the translation
    no_matching_synset: str = "no_matching_synset"  # aligned, but the translation matches none of the synsets
    not_aligned: str = "not_aligned"  # found in the parallel text, but GIZA++ aligned no English word
    not_found: str = "not_found"  # the token could not be located in the parallel text
    no_parallel_text: str = "no_parallel_text"  # the PROIEL text is not in the Dynamic Lexicon


class TokenTranslation:
    def __init__(self, status: str, english_words: list[str] = None, matched_synsets: list[str] = None):
        self.status: str = status
        self.english_words: list[str] = english_words or []
        self.matched_synsets: list[str] = matched_synsets or []


def normalize_form(form: str) -> str:
    return form.lower().replace("v", "u").replace("j", "i")


class ParallelSentence:
    """ One aligned unit of the Dynamic Lexicon: Latin and English words, and the alignment between them. """

    def __init__(self, document_id: str):
        self.document_id: str = document_id
        self.latin_forms: list[str] = []
        self.english_forms: list[str] = []
        # for each Latin word: the positions of its aligned English words, in English word order
        self.english_positions_by_latin_position: list[list[int]] = []


def load_parallel_sentences(parallel_path: str) -> list[ParallelSentence]:
    parallel_sentences: list[ParallelSentence] = []
    for _, sentence in ElementTree.iterparse(parallel_path):
        if sentence.tag != "sentence":
            continue
        parallel_sentence: ParallelSentence = ParallelSentence(sentence.get("document_id"))
        english_words = sentence.find("wds[@lnum='L2']")
        english_position_by_number: dict[str, int] = dict()
        for english_position, english_word in enumerate(english_words.findall("w") if english_words is not None else []):
            english_position_by_number[english_word.get("n")] = english_position
            parallel_sentence.english_forms.append(english_word.findtext("text") or "")
        for latin_word in sentence.find("wds[@lnum='L1']").findall("w"):
            parallel_sentence.latin_forms.append(latin_word.findtext("text") or "")
            english_numbers: list[str] = latin_word.find("refs").get("nrefs", "").split()
            parallel_sentence.english_positions_by_latin_position.append(sorted(
                english_position_by_number[number] for number in english_numbers if number in english_position_by_number))
        parallel_sentences.append(parallel_sentence)
        sentence.clear()
    return parallel_sentences


def load_parallel_words(parallel_sentences: list[ParallelSentence]) -> tuple[list[tuple[str, list[str]]],
                                                                             list[tuple[int, int]]]:
    """ Returns the Latin words of the parallel text in order, each with its aligned English words, and where each
    word is located (sentence index, word index). Punctuation is skipped on both sides. """
    parallel_words: list[tuple[str, list[str]]] = []
    locations: list[tuple[int, int]] = []
    for sentence_index, parallel_sentence in enumerate(parallel_sentences):
        for latin_position, latin_form in enumerate(parallel_sentence.latin_forms):
            if not latin_form.isalpha():
                continue
            english_words: list[str] = [
                parallel_sentence.english_forms[english_position] for english_position in
                parallel_sentence.english_positions_by_latin_position[latin_position]
                if re.search(r"[a-z]", parallel_sentence.english_forms[english_position])]
            parallel_words.append((normalize_form(latin_form), english_words))
            locations.append((sentence_index, latin_position))
    return parallel_words, locations


def merge_enclitics(token_keys: list[tuple[str, int]], forms: list[str]) -> tuple[list[tuple[str, int]], list[str]]:
    """ dominum que -> dominumque, so that PROIEL forms match the parallel text; keys keep the host token. """
    merged_keys: list[tuple[str, int]] = []
    merged_forms: list[str] = []
    for token_key, form in zip(token_keys, forms):
        if form in enclitic_forms and merged_forms:
            merged_forms[-1] += form
        else:
            merged_keys.append(token_key)
            merged_forms.append(form)
    return merged_keys, merged_forms


def locate_tokens(proiel_forms: list[str], parallel_forms: list[str]) -> dict[int, int]:
    """ PROIEL position -> parallel text position, for all positions covered by an n-gram that is unique in both texts
    and points to an identical word form. """
    positions_by_ngram: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for position in range(len(parallel_forms) - anchor_length + 1):
        positions_by_ngram[tuple(parallel_forms[position:position + anchor_length])].append(position)
    proiel_ngram_counter: Counter[tuple[str, ...]] = Counter(
        tuple(proiel_forms[position:position + anchor_length])
        for position in range(len(proiel_forms) - anchor_length + 1))
    votes_by_proiel_position: dict[int, Counter[int]] = defaultdict(Counter)
    for start in range(len(proiel_forms) - anchor_length + 1):
        ngram: tuple[str, ...] = tuple(proiel_forms[start:start + anchor_length])
        parallel_positions: list[int] = positions_by_ngram.get(ngram, [])
        if len(parallel_positions) != 1 or proiel_ngram_counter[ngram] != 1:
            continue
        for offset in range(anchor_length):
            votes_by_proiel_position[start + offset][parallel_positions[0] + offset] += 1
    return {proiel_position: votes.most_common(1)[0][0] for proiel_position, votes in votes_by_proiel_position.items()
            if parallel_forms[votes.most_common(1)[0][0]] == proiel_forms[proiel_position]}


def get_english_candidates(english_words: list[str], english_wordnet) -> set[str]:
    """ The aligned words, their noun base forms, and the whole aligned phrase (for names like 'holy spirit'). """
    candidates: set[str] = set()
    for english_word in english_words:
        candidates.add(english_word)
        candidates |= get_noun_base_forms(english_word, english_wordnet)
    if len(english_words) > 1:
        candidates.add(" ".join(english_words))
        for last_base_form in get_noun_base_forms(english_words[-1], english_wordnet):
            candidates.add(" ".join(english_words[:-1] + [last_base_form]))
    return candidates


def select_synsets(english_words: list[str], lemma_synsets: set[str],
                   english_lemma_names_by_synset: dict[str, list[str]], english_wordnet) -> list[str]:
    """ The synsets of the Latin lemma that have one of the (base forms of the) aligned English words as a name. """
    english_candidates: set[str] = get_english_candidates(english_words, english_wordnet)
    return sorted(synset for synset in lemma_synsets
                  if english_candidates & set(english_lemma_names_by_synset.get(synset, [])))


def translate_tokens(tokens_by_proiel_text: dict[str, list[tuple[tuple[str, int], str]]],
                     wanted_lemmata_by_token_key: dict[tuple[str, int], str], synsets_by_lemma: dict[str, set[str]],
                     english_lemma_names_by_synset: dict[str, list[str]],
                     english_wordnet) -> dict[tuple[str, int], TokenTranslation]:
    """
    tokens_by_proiel_text: PROIEL text -> all tokens in order as ((sentence ID, token ID), form)
    wanted_lemmata_by_token_key: the noun tokens to translate -> their (normalized) Latin WordNet lemma
    Returns: (sentence ID, token ID) -> translation and the synsets it selects
    """
    translation_by_token_key: dict[tuple[str, int], TokenTranslation] = dict()
    for proiel_text, tokens in tokens_by_proiel_text.items():
        wanted_keys: list[tuple[str, int]] = [key for key, _ in tokens if key in wanted_lemmata_by_token_key]
        if proiel_text not in parallel_file_by_proiel_text:
            translation_by_token_key.update({key: TokenTranslation(TranslationStatus.no_parallel_text)
                                             for key in wanted_keys})
            continue
        parallel_words, _ = load_parallel_words(load_parallel_sentences(
            os.path.join(parallel_text_dir, parallel_file_by_proiel_text[proiel_text])))
        token_keys, forms = merge_enclitics([key for key, _ in tokens], [normalize_form(form) for _, form in tokens])
        parallel_position_by_proiel_position: dict[int, int] = locate_tokens(
            forms, [latin_form for latin_form, _ in parallel_words])
        position_by_token_key: dict[tuple[str, int], int] = {key: position for position, key in enumerate(token_keys)}
        for key in wanted_keys:
            parallel_position: int | None = parallel_position_by_proiel_position.get(position_by_token_key.get(key, -1))
            if parallel_position is None:
                translation_by_token_key[key] = TokenTranslation(TranslationStatus.not_found)
                continue
            english_words: list[str] = parallel_words[parallel_position][1]
            if not english_words:
                translation_by_token_key[key] = TokenTranslation(TranslationStatus.not_aligned)
                continue
            matched_synsets: list[str] = select_synsets(
                english_words, synsets_by_lemma.get(wanted_lemmata_by_token_key[key], set()),
                english_lemma_names_by_synset, english_wordnet)
            translation_by_token_key[key] = TokenTranslation(
                TranslationStatus.matched if matched_synsets else TranslationStatus.no_matching_synset, english_words,
                matched_synsets)
    return translation_by_token_key
