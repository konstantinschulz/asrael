"""
Extracts noun pairs from the LiLa Latin WordNet (revised version, queried via SPARQL) for all nouns that co-occur
in a PROIEL sentence:
- hypernymy (hyponym -> transitive hypernym) and synonymy (shared synset),
- co-hyponymy (closest common hypernym; the distance is the sum of the steps from both nouns).
The output is the WordNet-based part of the candidate pool for the hyponymy gold standard:
every pair still needs to be checked manually in context.

The Latin lemma-synset links come from LiLa. LiLa's synsets are Princeton WordNet 3.1 synsets, but the export only
contains the hypernymy links of synsets that have a Latin lemma, so chains break wherever two synsets without Latin
lemmata follow each other. We therefore complete the hierarchy with the (otherwise identical) links from PWN 3.1.

Two transparent quality checks reduce the candidates before the manual annotation:
1. Sense links: a Latin lemma-synset link is kept only if the English glosses of the lemma in Whitaker's Words
   contain one of the synset's English lemma names (see latin_dictionary.py).
2. Syntax: each co-occurrence is classified by the dependency path between the two nouns; configurations without
   evidence for a paradigmatic relation are discarded with an explicit reason, and the WordNet relation is turned
   into a suggested relation by explicit rules (see syntactic_configuration.py).
3. Translation (only reported, nothing is discarded): for Caesar, Cicero's letters to Atticus and the Vulgate, the
   English word that the translator chose for each noun token selects synsets of the Latin lemma; the candidate
   files show whether this supports the senses that connect the pair (see parallel_translation.py).

Requirements: GraphDB with the LiLa Latin WordNet (data/latinwordnet_revision_lila/lwn31.ttl) in a repository,
NLTK with the 'wordnet31' data (python -c "import nltk; nltk.download('wordnet31')"),
Whitaker's Words in data/whitakers_words (DICTLINE.GEN and UNIQUES.LAT from github.com/mk270/whitakers-words),
and the Dynamic Lexicon parallel texts listed in parallel_translation.py in data/dynamic_lexicon.

Run from the python/ folder, e.g.:
.conda/bin/python wordnet_proiel_pairs.py --minimum-frequency 10 --maximum-distance 3
"""
import argparse
import csv
import glob
import io
import os
import re
import urllib.parse
import urllib.request
import warnings
from collections import Counter, defaultdict, deque
from itertools import combinations

import nltk
from nltk.corpus.reader.wordnet import WordNetCorpusReader

from latin_dictionary import SenseCheck, check_sense_links
from parallel_translation import TokenTranslation, TranslationStatus, parallel_file_by_proiel_text, translate_tokens
from syntactic_configuration import Token, classify_configuration, discard_reason_by_configuration, \
    find_closest_tokens, suggest_relation

asrael_dir: str = os.path.abspath("..")
proiel_dir: str = os.path.join(asrael_dir, "data", "proiel_conllu")
output_dir: str = os.path.abspath("output")
default_sparql_endpoint: str = "http://localhost:7200/repositories/LatinWordNet"
sparql_prefixes: str = """
PREFIX ontolex: <http://www.w3.org/ns/lemon/ontolex#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX wn: <https://globalwordnet.github.io/schemas/wn#>
"""
# all Latin noun lemmata with their synsets (only noun synsets, i.e. IDs ending in '-n')
lemma_synset_query: str = sparql_prefixes + """
SELECT DISTINCT ?label ?synset ?definition WHERE {
    ?entry a ontolex:LexicalEntry ; rdfs:label ?label ; ontolex:sense ?sense .
    ?sense ontolex:isLexicalizedSenseOf ?synset .
    FILTER(STRENDS(STR(?synset), "-n"))
    OPTIONAL { ?synset skos:definition ?definition }
}"""
# hypernymy links are stated in both directions, but each only for synsets with Latin lemmata, so we take the union
hypernymy_query_template: str = sparql_prefixes + """
SELECT DISTINCT ?child ?parent WHERE {
    { ?child wn:HYPERNYM ?parent } UNION { ?parent wn:HYPONYM ?child }
    FILTER(STRENDS(STR(?child), "-n") && STRENDS(STR(?parent), "-n"))
}"""


class SentenceInfo:
    def __init__(self, source: str, text: str, proiel_text: str):
        self.source: str = source
        self.text: str = text
        # name of the PROIEL file without extension, e.g. caes-gal
        self.proiel_text: str = proiel_text
        self.tokens: list[Token] = []


class ProielNoun:
    def __init__(self, proiel_lemma: str):
        self.proiel_lemma: str = proiel_lemma
        # all original PROIEL lemmata merged into this noun, e.g. os#1 and os#2
        self.proiel_lemmata: set[str] = {proiel_lemma}
        self.frequency: int = 0
        # sentence ID -> word forms of this noun in that sentence
        self.forms_by_sentence_id: dict[str, list[str]] = defaultdict(list)


class WordNet:
    def __init__(self):
        self.synsets_by_lemma: dict[str, set[str]] = defaultdict(set)
        self.lemmata_by_synset: dict[str, set[str]] = defaultdict(set)
        self.hypernyms_by_synset: dict[str, set[str]] = defaultdict(set)
        self.gloss_by_synset: dict[str, str] = dict()
        # (Latin lemma, synset) -> (sense check result, matched English lemma name)
        self.check_by_sense_link: dict[tuple[str, str], tuple[str, str]] = dict()

    def describe_synsets(self, synsets: list[str], lemma: str = "") -> str:
        descriptions: list[str] = []
        for synset in synsets:
            check, matched_english_name = self.check_by_sense_link.get((lemma, synset), ("", ""))
            check_text: str = f" [{check}: {matched_english_name}]" if matched_english_name else (
                f" [{check}]" if check else "")
            descriptions.append(f"{synset}: {self.gloss_by_synset.get(synset, '')}{check_text}")
        return " | ".join(descriptions)


class SenseConnection:
    """ One way in which two lemmata are connected in WordNet, via one synset of each lemma. """

    def __init__(self, first_synset: str, second_synset: str, common_hypernym_synset: str = ""):
        self.first_synset: str = first_synset
        self.second_synset: str = second_synset
        self.common_hypernym_synset: str = common_hypernym_synset


class NounPair:
    def __init__(self, first_noun: ProielNoun, second_noun: ProielNoun, first_key: str, second_key: str,
                 relation: str, wordnet_distance: int):
        # for hypernymy, the first noun is the hyponym and the second noun the hypernym
        self.first_noun: ProielNoun = first_noun
        self.second_noun: ProielNoun = second_noun
        # normalized lemmata as used in the Latin WordNet
        self.first_key: str = first_key
        self.second_key: str = second_key
        self.relation: str = relation
        # synonymy: 0; hypernymy: steps from hyponym to hypernym; co-hyponymy: steps from both nouns to the common hypernym
        self.wordnet_distance: int = wordnet_distance
        # all sense combinations that reach the minimal distance, because we cannot know yet which sense is used
        self.sense_connections: list[SenseConnection] = []

    def get_cooccurrence_sentence_ids(self) -> list[str]:
        shared_sentence_ids: set[str] = set(self.first_noun.forms_by_sentence_id) & set(
            self.second_noun.forms_by_sentence_id)
        return sorted(shared_sentence_ids, key=int)


class AnnotationCandidate:
    """ One lemma pair in one sentence, i.e. one passage to be annotated. """

    def __init__(self, pair: NounPair, sentence_id: str, first_token_id: int, second_token_id: int,
                 configuration: str, dependency_path: str):
        self.pair: NounPair = pair
        self.sentence_id: str = sentence_id
        self.first_token_id: int = first_token_id
        self.second_token_id: int = second_token_id
        self.configuration: str = configuration
        self.dependency_path: str = dependency_path
        self.suggested_relation, self.suggestion_rule = suggest_relation(pair.relation, configuration)
        self.discard_reason: str = discard_reason_by_configuration.get(configuration, "")


def normalize_lemma(lemma: str) -> str:
    """ Maps PROIEL and WordNet spellings to a common key: lowercase, u for v, i for j, no homograph index. """
    lemma_without_index: str = lemma.split("#")[0]
    return lemma_without_index.lower().replace("v", "u").replace("j", "i")


def get_spelling_variants(lemma: str) -> list[str]:
    """ Resolves optional letters in PROIEL lemmata, e.g. 'hiem(p)s' -> ['hiemps', 'hiems']. """
    with_optional_letters: str = re.sub(r"[()]", "", lemma)
    without_optional_letters: str = re.sub(r"\(.*?\)", "", lemma)
    return list(dict.fromkeys([normalize_lemma(with_optional_letters), normalize_lemma(without_optional_letters)]))


def load_proiel_nouns(include_proper_nouns: bool) -> tuple[dict[str, ProielNoun], dict[str, SentenceInfo]]:
    """ Counts noun lemmata in all PROIEL CoNLL-U files and remembers the sentences (and forms) they occur in. """
    accepted_parts_of_speech: set[str] = {"NOUN", "PROPN"} if include_proper_nouns else {"NOUN"}
    nouns_by_proiel_lemma: dict[str, ProielNoun] = dict()
    sentences_by_id: dict[str, SentenceInfo] = dict()
    for conllu_path in sorted(glob.glob(os.path.join(proiel_dir, "*.conllu"))):
        proiel_text: str = os.path.basename(conllu_path).rsplit(".", 1)[0]
        current_source: str = ""
        current_text: str = ""
        current_sentence_id: str = ""
        for line in open(conllu_path, encoding="utf8"):
            line = line.rstrip("\n")
            if line.startswith("# source"):
                current_source = line.split("=", 1)[1].strip()
            elif line.startswith("# text"):
                current_text = line.split("=", 1)[1].strip()
            elif line.startswith("# sent_id"):
                current_sentence_id = line.split("=", 1)[1].strip()
                sentences_by_id[current_sentence_id] = SentenceInfo(current_source, current_text, proiel_text)
            if not line or line.startswith("#"):
                continue
            token_parts: list[str] = line.split("\t")
            if "-" in token_parts[0] or "." in token_parts[0]:
                continue
            sentences_by_id[current_sentence_id].tokens.append(
                Token(int(token_parts[0]), token_parts[1], token_parts[2], int(token_parts[6]), token_parts[7],
                      token_parts[3]))
            if token_parts[3] not in accepted_parts_of_speech:
                continue
            proiel_lemma: str = token_parts[2]
            noun: ProielNoun = nouns_by_proiel_lemma.setdefault(proiel_lemma, ProielNoun(proiel_lemma))
            noun.frequency += 1
            noun.forms_by_sentence_id[current_sentence_id].append(token_parts[1])
    return nouns_by_proiel_lemma, sentences_by_id


def merge_spelling_variants(nouns_by_proiel_lemma: dict[str, ProielNoun], wordnet: WordNet) -> dict[str, ProielNoun]:
    """ Maps every PROIEL lemma to the first spelling variant that the Latin WordNet knows and merges nouns with the same key. """
    nouns_by_key: dict[str, ProielNoun] = dict()
    for proiel_lemma, noun in sorted(nouns_by_proiel_lemma.items(), key=lambda item: -item[1].frequency):
        spelling_variants: list[str] = get_spelling_variants(proiel_lemma)
        key: str = next((variant for variant in spelling_variants if variant in wordnet.synsets_by_lemma),
                        spelling_variants[0])
        # homographs like os#1 'mouth' and os#2 'bone' share one key, so they are merged here
        if key not in nouns_by_key:
            nouns_by_key[key] = ProielNoun(key if "#" in proiel_lemma else proiel_lemma)
        merged_noun: ProielNoun = nouns_by_key[key]
        merged_noun.proiel_lemmata.add(proiel_lemma)
        merged_noun.frequency += noun.frequency
        for sentence_id, forms in noun.forms_by_sentence_id.items():
            merged_noun.forms_by_sentence_id[sentence_id].extend(forms)
    return nouns_by_key


def run_sparql_query(sparql_endpoint: str, query: str) -> list[dict[str, str]]:
    request = urllib.request.Request(sparql_endpoint, data=urllib.parse.urlencode({"query": query}).encode(),
                                     headers={"Accept": "text/csv"})
    with urllib.request.urlopen(request) as response:
        return list(csv.DictReader(io.StringIO(response.read().decode("utf8"))))


def get_synset_id(synset_uri: str) -> str:
    """ http://lila-erc.eu/.../LexicalConcept/02821967-n -> 02821967-n (a PWN 3.1 offset plus part of speech) """
    return synset_uri.rsplit("/", 1)[1]


def load_latin_wordnet(sparql_endpoint: str, include_instance_hypernyms: bool) -> WordNet:
    wordnet: WordNet = WordNet()
    for row in run_sparql_query(sparql_endpoint, lemma_synset_query):
        synset: str = get_synset_id(row["synset"])
        lemma: str = normalize_lemma(row["label"])
        wordnet.synsets_by_lemma[lemma].add(synset)
        wordnet.lemmata_by_synset[synset].add(lemma)
        wordnet.gloss_by_synset[synset] = row["definition"]
    relation_names: list[tuple[str, str]] = [("hypernym", "hyponym")]
    if include_instance_hypernyms:
        relation_names.append(("instance_hypernym", "instance_hyponym"))
    for hypernym_relation, hyponym_relation in relation_names:
        query: str = hypernymy_query_template.replace("HYPERNYM", hypernym_relation).replace("HYPONYM", hyponym_relation)
        for row in run_sparql_query(sparql_endpoint, query):
            wordnet.hypernyms_by_synset[get_synset_id(row["child"])].add(get_synset_id(row["parent"]))
    return wordnet


def load_princeton_wordnet() -> WordNetCorpusReader:
    # NLTK warns about every lookup of a missing offset; we only iterate over existing synsets anyway
    warnings.filterwarnings("ignore", module="nltk")
    return WordNetCorpusReader(nltk.data.find("corpora/wordnet31.zip/wordnet31/"), None)


def get_english_lemma_names_by_synset(princeton_wordnet: WordNetCorpusReader) -> dict[str, list[str]]:
    """ 02821967-n -> ['bed'] """
    return {f"{synset.offset():08d}-n": [name.replace("_", " ").lower() for name in synset.lemma_names()]
            for synset in princeton_wordnet.all_synsets("n")}


def complete_hierarchy_with_pwn31(wordnet: WordNet, princeton_wordnet: WordNetCorpusReader,
                                  include_instance_hypernyms: bool) -> int:
    """ Adds the hypernymy links that the LiLa export omits; returns the number of added links. """
    added_link_count: int = 0
    for princeton_synset in princeton_wordnet.all_synsets("n"):
        child_synset: str = f"{princeton_synset.offset():08d}-n"
        wordnet.gloss_by_synset.setdefault(child_synset, princeton_synset.definition())
        parent_synsets = princeton_synset.hypernyms()
        if include_instance_hypernyms:
            parent_synsets += princeton_synset.instance_hypernyms()
        for parent_synset in parent_synsets:
            parent_synset_id: str = f"{parent_synset.offset():08d}-n"
            if parent_synset_id not in wordnet.hypernyms_by_synset[child_synset]:
                wordnet.hypernyms_by_synset[child_synset].add(parent_synset_id)
                added_link_count += 1
    return added_link_count


def remove_rejected_sense_links(wordnet: WordNet, lemma_keys: set[str]) -> Counter[str]:
    """ Removes the links that Whitaker's Words does not support; returns the check results for the given lemmata. """
    check_counter: Counter[str] = Counter()
    for (lemma, synset), (check, _) in wordnet.check_by_sense_link.items():
        if lemma in lemma_keys:
            check_counter[check] += 1
        if check == SenseCheck.rejected:
            wordnet.synsets_by_lemma[lemma].discard(synset)
            wordnet.lemmata_by_synset[synset].discard(lemma)
    return check_counter


def get_hypernym_distances(start_synset: str, hypernyms_by_synset: dict[str, set[str]],
                           maximum_distance: int) -> dict[str, int]:
    """ Breadth-first search upwards through the hierarchy; returns the shortest distance to every ancestor synset. """
    distance_by_synset: dict[str, int] = {start_synset: 0}
    synsets_to_visit: deque[str] = deque([start_synset])
    while synsets_to_visit:
        current_synset: str = synsets_to_visit.popleft()
        if distance_by_synset[current_synset] == maximum_distance:
            continue
        for hypernym_synset in hypernyms_by_synset.get(current_synset, set()):
            # the check also protects against cycles in the WordNet data
            if hypernym_synset not in distance_by_synset:
                distance_by_synset[hypernym_synset] = distance_by_synset[current_synset] + 1
                synsets_to_visit.append(hypernym_synset)
    return distance_by_synset


def get_ancestors_by_lemma(nouns_by_key: dict[str, ProielNoun], wordnet: WordNet,
                           maximum_distance: int) -> dict[str, list[tuple[str, int, str]]]:
    """ For each lemma: all (ancestor synset, distance, own synset), including its own synsets at distance 0. """
    return {key: [(ancestor_synset, distance, own_synset)
                  for own_synset in sorted(wordnet.synsets_by_lemma.get(key, set()))
                  for ancestor_synset, distance in get_hypernym_distances(
                      own_synset, wordnet.hypernyms_by_synset, maximum_distance).items()]
            for key in nouns_by_key}


def cooccur(first_noun: ProielNoun, second_noun: ProielNoun) -> bool:
    return not first_noun.forms_by_sentence_id.keys().isdisjoint(second_noun.forms_by_sentence_id.keys())


def add_connection(pairs_by_lemmata: dict[tuple[str, str], NounPair], lemma_pair: tuple[str, str],
                   nouns_by_key: dict[str, ProielNoun], relation: str, wordnet_distance: int,
                   sense_connection: SenseConnection) -> None:
    """ Keeps only the sense combinations with the minimal distance for every lemma pair. """
    previous_pair: NounPair | None = pairs_by_lemmata.get(lemma_pair)
    if previous_pair is None or wordnet_distance < previous_pair.wordnet_distance:
        previous_pair = NounPair(nouns_by_key[lemma_pair[0]], nouns_by_key[lemma_pair[1]], lemma_pair[0],
                                 lemma_pair[1], relation, wordnet_distance)
        pairs_by_lemmata[lemma_pair] = previous_pair
    if wordnet_distance == previous_pair.wordnet_distance:
        previous_pair.sense_connections.append(sense_connection)


def extract_hypernymy_pairs(nouns_by_key: dict[str, ProielNoun], wordnet: WordNet,
                            ancestors_by_lemma: dict[str, list[tuple[str, int, str]]],
                            only_cooccurring: bool) -> dict[tuple[str, str], NounPair]:
    pairs_by_lemmata: dict[tuple[str, str], NounPair] = dict()
    for hyponym_key, ancestors in ancestors_by_lemma.items():
        for ancestor_synset, wordnet_distance, own_synset in ancestors:
            for hypernym_key in wordnet.lemmata_by_synset.get(ancestor_synset, set()):
                if hypernym_key == hyponym_key or hypernym_key not in nouns_by_key:
                    continue
                # synonymy is symmetric, so we keep only one direction
                if wordnet_distance == 0 and hypernym_key < hyponym_key:
                    continue
                if only_cooccurring and not cooccur(nouns_by_key[hyponym_key], nouns_by_key[hypernym_key]):
                    continue
                add_connection(pairs_by_lemmata, (hyponym_key, hypernym_key), nouns_by_key,
                               "synonymy" if wordnet_distance == 0 else "hypernymy", wordnet_distance,
                               SenseConnection(own_synset, ancestor_synset))
    # a pair can be connected as synonyms via one sense and as hypernymy via another; the shortest connection wins
    for (first_key, second_key), pair in list(pairs_by_lemmata.items()):
        reverse_synonymy: NounPair | None = pairs_by_lemmata.get((second_key, first_key))
        if pair.relation == "hypernymy" and reverse_synonymy is not None and reverse_synonymy.relation == "synonymy":
            del pairs_by_lemmata[(first_key, second_key)]
    return pairs_by_lemmata


def extract_cohyponymy_pairs(nouns_by_key: dict[str, ProielNoun],
                             ancestors_by_lemma: dict[str, list[tuple[str, int, str]]],
                             related_lemma_pairs: set[frozenset[str]], maximum_distance: int,
                             only_cooccurring: bool) -> dict[tuple[str, str], NounPair]:
    """ Finds the closest common hypernym for all lemma pairs that are not already synonyms or in a hypernymy relation. """
    # each noun needs at least one step to the common hypernym, so neither can be further away than maximum_distance - 1
    descendants_by_ancestor: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    for key, ancestors in ancestors_by_lemma.items():
        for ancestor_synset, distance, own_synset in ancestors:
            if 1 <= distance <= maximum_distance - 1:
                descendants_by_ancestor[ancestor_synset].append((key, distance, own_synset))
    pairs_by_lemmata: dict[tuple[str, str], NounPair] = dict()
    for ancestor_synset, descendants in descendants_by_ancestor.items():
        for first_descendant, second_descendant in combinations(sorted(descendants), 2):
            first_key, first_distance, first_synset = first_descendant
            second_key, second_distance, second_synset = second_descendant
            combined_distance: int = first_distance + second_distance
            if first_key == second_key or combined_distance > maximum_distance:
                continue
            if frozenset((first_key, second_key)) in related_lemma_pairs:
                continue
            if only_cooccurring and not cooccur(nouns_by_key[first_key], nouns_by_key[second_key]):
                continue
            add_connection(pairs_by_lemmata, (first_key, second_key), nouns_by_key, "co-hyponymy", combined_distance,
                           SenseConnection(first_synset, second_synset, ancestor_synset))
    return pairs_by_lemmata


def describe_pair_synsets(pair: NounPair, wordnet: WordNet) -> tuple[str, str, str]:
    """ Glosses of the synsets that connect the pair: first noun, second noun, common hypernym. """
    connections: list[SenseConnection] = pair.sense_connections
    return (wordnet.describe_synsets(list(dict.fromkeys(connection.first_synset for connection in connections)),
                                     pair.first_key),
            wordnet.describe_synsets(list(dict.fromkeys(connection.second_synset for connection in connections)),
                                     pair.second_key),
            wordnet.describe_synsets(list(dict.fromkeys(
                connection.common_hypernym_synset for connection in connections if connection.common_hypernym_synset))))


def write_pairs(noun_pairs: list[NounPair], output_path: str, wordnet: WordNet, maximum_listed_sentences: int) -> None:
    """ One row per lemma pair. For hypernymy, the first noun is the hyponym and the second noun the hypernym. """
    # how many PROIEL nouns are paired with the second noun: helps to spot 'super-hypernyms' like res or homo
    first_noun_count_by_second_noun: Counter[tuple[str, str]] = Counter(
        (pair.relation, pair.second_noun.proiel_lemma) for pair in noun_pairs)
    column_names: list[str] = [
        "first_noun", "second_noun", "relation", "wordnet_distance", "first_noun_frequency", "second_noun_frequency",
        "first_noun_synset_count", "second_noun_synset_count", "first_nouns_with_this_second_noun",
        "sense_connection_count", "cooccurrence_sentence_count", "cooccurrence_sentence_ids", "first_noun_synsets",
        "second_noun_synsets", "common_hypernym_synsets"]
    with open(output_path, "w", encoding="utf8", newline="") as output_file:
        writer = csv.writer(output_file, delimiter="\t")
        writer.writerow(column_names)
        for pair in noun_pairs:
            cooccurrence_sentence_ids: list[str] = pair.get_cooccurrence_sentence_ids()
            writer.writerow([
                pair.first_noun.proiel_lemma, pair.second_noun.proiel_lemma, pair.relation, pair.wordnet_distance,
                pair.first_noun.frequency, pair.second_noun.frequency,
                len(wordnet.synsets_by_lemma.get(pair.first_key, set())),
                len(wordnet.synsets_by_lemma.get(pair.second_key, set())),
                first_noun_count_by_second_noun[(pair.relation, pair.second_noun.proiel_lemma)],
                len(pair.sense_connections), len(cooccurrence_sentence_ids),
                " ".join(cooccurrence_sentence_ids[:maximum_listed_sentences]), *describe_pair_synsets(pair, wordnet)])


def create_annotation_candidates(noun_pairs: list[NounPair],
                                 sentences_by_id: dict[str, SentenceInfo]) -> list[AnnotationCandidate]:
    annotation_candidates: list[AnnotationCandidate] = []
    for pair in noun_pairs:
        for sentence_id in pair.get_cooccurrence_sentence_ids():
            tokens: list[Token] = sentences_by_id[sentence_id].tokens
            closest_token_ids: tuple[int, int] = find_closest_tokens(
                pair.first_noun.proiel_lemmata, pair.second_noun.proiel_lemmata, tokens)
            configuration, dependency_path = classify_configuration(*closest_token_ids, tokens)
            annotation_candidates.append(
                AnnotationCandidate(pair, sentence_id, *closest_token_ids, configuration, dependency_path))
    return annotation_candidates


def translate_noun_tokens(sentences_by_id: dict[str, SentenceInfo], nouns_by_key: dict[str, ProielNoun],
                          lila_synsets_by_lemma: dict[str, set[str]],
                          english_lemma_names_by_synset: dict[str, list[str]], princeton_wordnet: WordNetCorpusReader
                          ) -> tuple[dict[tuple[str, int], TokenTranslation], dict[tuple[str, int], str]]:
    """ Translates all noun tokens of the given lemmata; returns the translations and the lemma of each token.
    The synsets are selected from all LiLa sense links, so the translation is independent of the dictionary check. """
    key_by_proiel_lemma: dict[str, str] = {
        proiel_lemma: key for key, noun in nouns_by_key.items() for proiel_lemma in noun.proiel_lemmata}
    tokens_by_proiel_text: dict[str, list[tuple[tuple[str, int], str]]] = defaultdict(list)
    lemma_by_token_key: dict[tuple[str, int], str] = dict()
    for sentence_id, sentence_info in sentences_by_id.items():
        for token in sentence_info.tokens:
            tokens_by_proiel_text[sentence_info.proiel_text].append(((sentence_id, token.token_id), token.form))
            if token.lemma in key_by_proiel_lemma and token.part_of_speech in ("NOUN", "PROPN"):
                lemma_by_token_key[(sentence_id, token.token_id)] = key_by_proiel_lemma[token.lemma]
    translation_by_token_key: dict[tuple[str, int], TokenTranslation] = translate_tokens(
        tokens_by_proiel_text, lemma_by_token_key, lila_synsets_by_lemma, english_lemma_names_by_synset,
        princeton_wordnet)
    return translation_by_token_key, lemma_by_token_key


def check_translation(translation: TokenTranslation | None, pair_synsets: set[str]) -> str:
    """ Does the translation select one of the synsets via which WordNet connects the pair? """
    if translation is None:
        return ""
    if translation.status != TranslationStatus.matched:
        return translation.status
    return "supports_pair_sense" if pair_synsets & set(translation.matched_synsets) else "other_sense"


def write_annotation_candidates(annotation_candidates: list[AnnotationCandidate], output_path: str,
                                sentences_by_id: dict[str, SentenceInfo], wordnet: WordNet,
                                translation_by_token_key: dict[tuple[str, int], TokenTranslation],
                                include_discard_reason: bool) -> None:
    """ One row per lemma pair and sentence. For hypernymy, the first noun is the hyponym. """
    column_names: list[str] = [
        "sentence_id", "source", "first_noun", "first_noun_forms", "second_noun", "second_noun_forms",
        "wordnet_relation", "wordnet_distance", "syntactic_configuration", "dependency_path", "suggested_relation",
        "suggestion_rule"] + (["discard_reason"] if include_discard_reason else []) + [
        "first_noun_translation", "first_noun_translation_check", "second_noun_translation",
        "second_noun_translation_check", "sentence_text", "first_noun_synsets", "second_noun_synsets",
        "common_hypernym_synsets", "first_noun_translation_synsets", "second_noun_translation_synsets",
        "annotated_relation", "annotator_comment"]
    with open(output_path, "w", encoding="utf8", newline="") as output_file:
        writer = csv.writer(output_file, delimiter="\t")
        writer.writerow(column_names)
        for candidate in annotation_candidates:
            pair: NounPair = candidate.pair
            sentence_info: SentenceInfo = sentences_by_id[candidate.sentence_id]
            first_translation: TokenTranslation | None = translation_by_token_key.get(
                (candidate.sentence_id, candidate.first_token_id))
            second_translation: TokenTranslation | None = translation_by_token_key.get(
                (candidate.sentence_id, candidate.second_token_id))
            writer.writerow([
                candidate.sentence_id, sentence_info.source, pair.first_noun.proiel_lemma,
                " ".join(pair.first_noun.forms_by_sentence_id[candidate.sentence_id]), pair.second_noun.proiel_lemma,
                " ".join(pair.second_noun.forms_by_sentence_id[candidate.sentence_id]), pair.relation,
                pair.wordnet_distance, candidate.configuration, candidate.dependency_path, candidate.suggested_relation,
                candidate.suggestion_rule] + ([candidate.discard_reason] if include_discard_reason else []) + [
                " ".join(first_translation.english_words) if first_translation else "",
                check_translation(first_translation, {connection.first_synset for connection in pair.sense_connections}),
                " ".join(second_translation.english_words) if second_translation else "",
                check_translation(second_translation,
                                  {connection.second_synset for connection in pair.sense_connections}),
                sentence_info.text, *describe_pair_synsets(pair, wordnet),
                wordnet.describe_synsets(first_translation.matched_synsets, pair.first_key) if first_translation else "",
                wordnet.describe_synsets(second_translation.matched_synsets, pair.second_key) if (
                    second_translation) else "", "", ""])


def write_translation_sense_shares(translation_by_token_key: dict[tuple[str, int], TokenTranslation],
                                   lemma_by_token_key: dict[tuple[str, int], str],
                                   sentences_by_id: dict[str, SentenceInfo], nouns_by_key: dict[str, ProielNoun],
                                   lila_synsets_by_lemma: dict[str, set[str]], wordnet: WordNet,
                                   output_path: str) -> None:
    """ Sense distribution per lemma and text according to the translations. A token whose translation matches
    several synsets counts as an equal fraction for each of them. """
    token_count_by_status: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    synset_share_counter: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    translation_counter: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for token_key, translation in translation_by_token_key.items():
        lemma: str = lemma_by_token_key[token_key]
        proiel_text: str = sentences_by_id[token_key[0]].proiel_text
        if proiel_text not in parallel_file_by_proiel_text:
            continue
        for text_group in (proiel_text, "all"):
            token_count_by_status[(lemma, text_group)][translation.status] += 1
            if translation.english_words:
                translation_counter[(lemma, text_group)][" ".join(translation.english_words)] += 1
            for synset in translation.matched_synsets:
                synset_share_counter[(lemma, text_group)][synset] += 1 / len(translation.matched_synsets)
    column_names: list[str] = [
        "lemma", "text", "lila_synset_count", "located_tokens", "aligned_tokens", "matched_tokens", "matched_share",
        "synset_shares", "unattested_synsets", "most_frequent_translations"]
    with open(output_path, "w", encoding="utf8", newline="") as output_file:
        writer = csv.writer(output_file, delimiter="\t")
        writer.writerow(column_names)
        for lemma, text_group in sorted(token_count_by_status, key=lambda key: (
                -nouns_by_key[key[0]].frequency, key[0], key[1] != "all", key[1])):
            status_counter: Counter[str] = token_count_by_status[(lemma, text_group)]
            located_count: int = sum(status_counter.values()) - status_counter[TranslationStatus.not_found]
            aligned_count: int = located_count - status_counter[TranslationStatus.not_aligned]
            matched_count: int = status_counter[TranslationStatus.matched]
            synset_shares: Counter[str] = synset_share_counter[(lemma, text_group)]
            writer.writerow([
                nouns_by_key[lemma].proiel_lemma, text_group, len(lila_synsets_by_lemma.get(lemma, set())),
                located_count, aligned_count, matched_count,
                f"{matched_count / aligned_count:.2f}" if aligned_count else "",
                " | ".join(f"{share / matched_count:.0%} {description}" for synset, share in synset_shares.most_common()
                           for description in [wordnet.describe_synsets([synset], lemma)]),
                wordnet.describe_synsets(sorted(lila_synsets_by_lemma.get(lemma, set()) - set(synset_shares)),
                                         lemma) if matched_count else "",
                ", ".join(f"{english} ({count})" for english, count in
                          translation_counter[(lemma, text_group)].most_common(8))])


def main():
    argument_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argument_parser.add_argument("--minimum-frequency", type=int, default=10,
                                 help="minimum PROIEL frequency of both nouns in a pair (default: 10)")
    argument_parser.add_argument("--maximum-distance", type=int, default=3,
                                 help="maximum number of hypernymy steps between hyponym and hypernym, and maximum "
                                      "sum of steps from two co-hyponyms to their common hypernym (default: 3)")
    argument_parser.add_argument("--include-non-cooccurring", action="store_true",
                                 help="also keep pairs whose nouns never occur in the same sentence")
    argument_parser.add_argument("--lila-hierarchy-only", action="store_true",
                                 help="do not complete the hypernymy hierarchy with Princeton WordNet 3.1")
    argument_parser.add_argument("--keep-unconfirmed-senses", action="store_true",
                                 help="do not remove sense links that Whitaker's Words does not support")
    argument_parser.add_argument("--include-proper-nouns", action="store_true",
                                 help="also use PROPN tokens and instance hypernymy (e.g. Babylon -> city)")
    argument_parser.add_argument("--sparql-endpoint", default=default_sparql_endpoint,
                                 help=f"SPARQL endpoint with the LiLa Latin WordNet (default: {default_sparql_endpoint})")
    argument_parser.add_argument("--maximum-listed-sentences", type=int, default=20,
                                 help="how many co-occurrence sentence IDs to list per pair (default: 20)")
    argument_parser.add_argument("--skip-translations", action="store_true",
                                 help="do not look up the English translations in the parallel texts (faster)")
    arguments = argument_parser.parse_args()
    only_cooccurring: bool = not arguments.include_non_cooccurring

    nouns_by_proiel_lemma, sentences_by_id = load_proiel_nouns(arguments.include_proper_nouns)
    wordnet: WordNet = load_latin_wordnet(arguments.sparql_endpoint, arguments.include_proper_nouns)
    princeton_wordnet: WordNetCorpusReader = load_princeton_wordnet()
    hierarchy_source: str = "LiLa"
    if not arguments.lila_hierarchy_only:
        added_link_count: int = complete_hierarchy_with_pwn31(wordnet, princeton_wordnet, arguments.include_proper_nouns)
        hierarchy_source = f"LiLa + {added_link_count} links from PWN 3.1"
    nouns_by_key: dict[str, ProielNoun] = merge_spelling_variants(nouns_by_proiel_lemma, wordnet)
    frequent_nouns_by_key: dict[str, ProielNoun] = {
        key: noun for key, noun in nouns_by_key.items() if noun.frequency >= arguments.minimum_frequency}
    matched_nouns: list[ProielNoun] = [
        noun for key, noun in frequent_nouns_by_key.items() if key in wordnet.synsets_by_lemma]
    english_lemma_names_by_synset: dict[str, list[str]] = get_english_lemma_names_by_synset(princeton_wordnet)
    wordnet.check_by_sense_link = check_sense_links(
        wordnet.synsets_by_lemma, english_lemma_names_by_synset, princeton_wordnet)
    sense_check_counter: Counter[str] = Counter(
        check for (lemma, _), (check, _) in wordnet.check_by_sense_link.items() if lemma in frequent_nouns_by_key)
    # the translations select from all LiLa sense links, including those that the dictionary check removes
    lila_synsets_by_lemma: dict[str, set[str]] = {
        lemma: set(synsets) for lemma, synsets in wordnet.synsets_by_lemma.items()}
    if not arguments.keep_unconfirmed_senses:
        remove_rejected_sense_links(wordnet, set(frequent_nouns_by_key))
    ancestors_by_lemma: dict[str, list[tuple[str, int, str]]] = get_ancestors_by_lemma(
        frequent_nouns_by_key, wordnet, arguments.maximum_distance)

    hypernymy_pairs_by_lemmata: dict[tuple[str, str], NounPair] = extract_hypernymy_pairs(
        frequent_nouns_by_key, wordnet, ancestors_by_lemma, only_cooccurring)
    related_lemma_pairs: set[frozenset[str]] = {frozenset(lemma_pair) for lemma_pair in hypernymy_pairs_by_lemmata}
    cohyponymy_pairs_by_lemmata: dict[tuple[str, str], NounPair] = extract_cohyponymy_pairs(
        frequent_nouns_by_key, ancestors_by_lemma, related_lemma_pairs, arguments.maximum_distance, only_cooccurring)
    noun_pairs: list[NounPair] = list(hypernymy_pairs_by_lemmata.values()) + list(cohyponymy_pairs_by_lemmata.values())
    relation_order: dict[str, int] = {"hypernymy": 0, "synonymy": 1, "co-hyponymy": 2}
    noun_pairs.sort(key=lambda pair: (relation_order[pair.relation], pair.wordnet_distance,
                                      -len(pair.get_cooccurrence_sentence_ids())))
    annotation_candidates: list[AnnotationCandidate] = create_annotation_candidates(noun_pairs, sentences_by_id)
    retained_candidates: list[AnnotationCandidate] = [
        candidate for candidate in annotation_candidates if not candidate.discard_reason]
    discarded_candidates: list[AnnotationCandidate] = [
        candidate for candidate in annotation_candidates if candidate.discard_reason]
    translation_by_token_key: dict[tuple[str, int], TokenTranslation] = dict()
    lemma_by_token_key: dict[tuple[str, int], str] = dict()
    if not arguments.skip_translations:
        translation_by_token_key, lemma_by_token_key = translate_noun_tokens(
            sentences_by_id, frequent_nouns_by_key, lila_synsets_by_lemma, english_lemma_names_by_synset,
            princeton_wordnet)

    os.makedirs(output_dir, exist_ok=True)
    file_suffix: str = f"min{arguments.minimum_frequency}_max{arguments.maximum_distance}" + (
        "" if only_cooccurring else "_all") + ("_lila" if arguments.lila_hierarchy_only else "") + (
        "_unchecked" if arguments.keep_unconfirmed_senses else "") + ".tsv"
    pairs_path: str = os.path.join(output_dir, f"wordnet_proiel_noun_pairs_{file_suffix}")
    write_pairs(noun_pairs, pairs_path, wordnet, arguments.maximum_listed_sentences)
    annotation_path: str = os.path.join(output_dir, f"wordnet_proiel_annotation_candidates_{file_suffix}")
    write_annotation_candidates(retained_candidates, annotation_path, sentences_by_id, wordnet,
                                translation_by_token_key, False)
    discarded_path: str = os.path.join(output_dir, f"wordnet_proiel_discarded_candidates_{file_suffix}")
    write_annotation_candidates(discarded_candidates, discarded_path, sentences_by_id, wordnet,
                                translation_by_token_key, True)
    written_paths: list[str] = [pairs_path, annotation_path, discarded_path]
    if translation_by_token_key:
        sense_shares_path: str = os.path.join(
            output_dir, f"wordnet_proiel_translation_sense_shares_min{arguments.minimum_frequency}.tsv")
        write_translation_sense_shares(translation_by_token_key, lemma_by_token_key, sentences_by_id,
                                       frequent_nouns_by_key, lila_synsets_by_lemma, wordnet, sense_shares_path)
        written_paths.append(sense_shares_path)

    # nouns without any WordNet synset are gaps in the reference, not evidence against hyponymy
    unmatched_nouns: list[ProielNoun] = sorted(
        (noun for noun in frequent_nouns_by_key.values() if noun not in matched_nouns), key=lambda noun: -noun.frequency)
    unmatched_path: str = os.path.join(output_dir, f"wordnet_proiel_unmatched_nouns_min{arguments.minimum_frequency}.tsv")
    with open(unmatched_path, "w", encoding="utf8") as unmatched_file:
        unmatched_file.write("lemma\tfrequency\n")
        unmatched_file.writelines(f"{noun.proiel_lemma}\t{noun.frequency}\n" for noun in unmatched_nouns)

    noun_token_count: int = sum(noun.frequency for noun in frequent_nouns_by_key.values())
    print(f"Latin WordNet (LiLa): {len(wordnet.synsets_by_lemma)} noun lemmata; hierarchy: {hierarchy_source}")
    print(f"PROIEL: {len(sentences_by_id)} sentences, {len(nouns_by_key)} noun lemmata in total, "
          f"{len(frequent_nouns_by_key)} with frequency >= {arguments.minimum_frequency} ({noun_token_count} tokens)")
    print(f"Found in the Latin WordNet: {len(matched_nouns)} lemmata "
          f"({len(matched_nouns) / len(frequent_nouns_by_key):.1%} of types, "
          f"{sum(noun.frequency for noun in matched_nouns) / noun_token_count:.1%} of tokens)")
    print("Sense links of these lemmata, checked with Whitaker's Words:", dict(sense_check_counter),
          "(rejected links kept)" if arguments.keep_unconfirmed_senses else "(rejected links removed)")
    print("Lemma pairs" + (" (co-occurring in a sentence)" if only_cooccurring else "") + " per relation:",
          dict(Counter(pair.relation for pair in noun_pairs)))
    print(f"Annotation candidates (lemma pair x sentence): {len(annotation_candidates)}, "
          f"retained: {len(retained_candidates)}, discarded: {len(discarded_candidates)}")
    print("Syntactic configurations:", dict(Counter(candidate.configuration for candidate in annotation_candidates)))
    print("Retained candidates per suggested relation:",
          dict(Counter(candidate.suggested_relation for candidate in retained_candidates)))
    if translation_by_token_key:
        print("Translations of noun tokens:", dict(Counter(
            translation.status for translation in translation_by_token_key.values())))
        print("Translation checks of retained candidates:", dict(Counter(
            check_translation(translation_by_token_key.get((candidate.sentence_id, token_id)), pair_synsets)
            for candidate in retained_candidates for token_id, pair_synsets in [
                (candidate.first_token_id, {connection.first_synset for connection in candidate.pair.sense_connections}),
                (candidate.second_token_id,
                 {connection.second_synset for connection in candidate.pair.sense_connections})])))
    print("Written:", *written_paths, unmatched_path, sep="\n  ")


if __name__ == "__main__":
    main()
