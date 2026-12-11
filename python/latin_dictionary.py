"""
Latin-English noun glosses from Whitaker's Words (data/whitakers_words/DICTLINE.GEN and UNIQUES.LAT), used to check
whether a Latin WordNet sense link is supported by an independent dictionary: a link from a Latin lemma to a synset
is confirmed if one of the synset's English lemma names occurs among the English glosses of the Latin lemma.
"""
import os
import re
from collections import defaultdict

whitaker_dir: str = os.path.join(os.path.abspath(".."), "data", "whitakers_words")
# nominative singular (and plural, for pluralia tantum like castra) endings per declension, appended to the first stem;
# the third declension stores the nominative singular as its first stem
nominative_endings_by_declension: dict[str, list[str]] = {
    "1": ["a", "ae", "e", "es", "as"], "2": ["us", "um", "", "i", "a", "os", "on"], "4": ["us", "u", "ua"],
    "5": ["es"], "9": [""]}
# in DICTLINE.GEN, part of speech, declension, variant, gender and kind are followed by five flags, then the meaning
noun_line_pattern = re.compile(r"^N\s+(\d)\s+\d\s+\S\s+\S\s+\S \S \S \S \S\s(.*)$")
stem_column_width: int = 19


class SenseCheck:
    confirmed: str = "confirmed"
    rejected: str = "rejected"
    not_in_dictionary: str = "not_in_dictionary"


def normalize_latin(word: str) -> str:
    return word.lower().replace("v", "u").replace("j", "i")


def load_noun_glosses() -> dict[str, list[str]]:
    """ Returns: normalized Latin nominative -> list of English meaning strings (one per dictionary entry). """
    glosses_by_lemma: dict[str, list[str]] = defaultdict(list)
    for line in open(os.path.join(whitaker_dir, "DICTLINE.GEN"), encoding="latin-1"):
        line = line.rstrip("\r\n")
        stems: list[str] = [line[start:start + stem_column_width].strip() for start in range(0, 4 * stem_column_width,
                                                                                               stem_column_width)]
        noun_match = noun_line_pattern.match(line[4 * stem_column_width:])
        if not noun_match:
            continue
        declension, meaning = noun_match.groups()
        if declension == "3":
            nominatives: set[str] = {stems[0]} | ({stems[1] + "es", stems[1] + "a"} if stems[1] else set())
        else:
            nominatives = {stems[0] + ending for ending in nominative_endings_by_declension.get(declension, [""])}
        for nominative in nominatives:
            glosses_by_lemma[normalize_latin(nominative)].append(meaning)
    # UNIQUES.LAT lists irregular forms (e.g. deus) as three lines: form, grammatical information, meaning
    unique_lines: list[str] = [line.rstrip("\r\n") for line in open(os.path.join(whitaker_dir, "UNIQUES.LAT"),
                                                                    encoding="latin-1")]
    for line_index in range(0, len(unique_lines) - 2, 3):
        form, grammatical_information, meaning = unique_lines[line_index:line_index + 3]
        if grammatical_information.startswith("N "):
            glosses_by_lemma[normalize_latin(form.strip())].append(meaning)
    return glosses_by_lemma


def get_noun_base_forms(english_word: str, english_wordnet) -> set[str]:
    """ All WordNet base forms: morphy() stops at the first one, e.g. 'days' -> 'days' (also a lemma), not 'day'. """
    return set(english_wordnet._morphy(english_word, "n"))


def get_english_gloss_words(meanings: list[str], english_wordnet) -> set[str]:
    """ Splits meanings like 'man, human being, person; [novus homo => nouveau riche]' into phrases, words and
    their English base forms (e.g. 'heavens' -> 'heaven'). Bracketed usage examples are ignored. """
    gloss_words: set[str] = set()
    for meaning in meanings:
        meaning_without_examples: str = re.sub(r"\[.*?\]", "", meaning)
        for phrase in re.split(r"[;,/()|]", meaning_without_examples):
            phrase = re.sub(r"^(a|an|the|to)\s+", "", phrase.strip().lower())
            if not phrase:
                continue
            gloss_words.add(phrase)
            for word in re.findall(r"[a-z]+(?:[-'][a-z]+)?", phrase):
                gloss_words.add(word)
                gloss_words |= get_noun_base_forms(word, english_wordnet)
    return gloss_words


def check_sense_links(synsets_by_lemma: dict[str, set[str]], english_lemma_names_by_synset: dict[str, list[str]],
                      english_wordnet) -> dict[tuple[str, str], tuple[str, str]]:
    """ Returns: (Latin lemma, synset) -> (check result, matched English lemma name or ''). """
    glosses_by_lemma: dict[str, list[str]] = load_noun_glosses()
    check_by_sense_link: dict[tuple[str, str], tuple[str, str]] = dict()
    for lemma, synsets in synsets_by_lemma.items():
        if lemma not in glosses_by_lemma:
            for synset in synsets:
                check_by_sense_link[(lemma, synset)] = (SenseCheck.not_in_dictionary, "")
            continue
        gloss_words: set[str] = get_english_gloss_words(glosses_by_lemma[lemma], english_wordnet)
        for synset in synsets:
            matched_names: list[str] = [name for name in english_lemma_names_by_synset.get(synset, [])
                                        if name in gloss_words]
            check_by_sense_link[(lemma, synset)] = (
                (SenseCheck.confirmed, matched_names[0]) if matched_names else (SenseCheck.rejected, ""))
    return check_by_sense_link
