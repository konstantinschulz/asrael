"""
Draws a random sample of PROIEL noun tokens from the texts that are in the Perseus Dynamic Lexicon, for a manual check
of the word alignment and of the synsets that the aligned English words select (see parallel_translation.py).

Sampling: noun tokens of lemmata with PROIEL frequency >= --minimum-frequency that could be located in the parallel
text (aligned or not), the same number per text, at most one token per PROIEL sentence and per parallel sentence,
drawn with a fixed random seed.

Output in output/alignment_check/: a TSV with the sample and empty judgment columns, and an HTML page that shows each
token with its alignment, records the judgments in the browser and exports them as a TSV with the same columns.

Guidelines for the judgments:
- Alignment: articles and possessives added by the translator do not count as extra words; words that translate
  another Latin token do ('an end of' for 'finem' is partial). If one English unit translates several Latin words
  together (animum advertit -> 'observes'), it is 'many_to_one' only if all of them are aligned to it, otherwise
  partial. If the translation lies outside the English unit, the sentence alignment failed ('unit_misaligned').
- Sense: a synset fits if a lexicographer would accept it as the best available WordNet sense of the token in this
  context; the translator's rendering counts if it matches such a synset. The sense judgment follows from the
  selected and fitting synsets: correct_selected (at least one selected synset fits), only_wrong_selected,
  fitting_synset_missed (nothing selected, but a synset fits) or no_synset_fits.

Run from the python/ folder, e.g.:
.conda/bin/python alignment_check_sample.py --tokens-per-text 50 --seed 1
"""

import argparse
import csv
import json
import os
import random
from collections import defaultdict

from parallel_translation import (
    ParallelSentence,
    TranslationStatus,
    load_parallel_sentences,
    load_parallel_words,
    locate_tokens,
    merge_enclitics,
    normalize_form,
    parallel_file_by_proiel_text,
    parallel_text_dir,
    select_synsets,
)
from wordnet_proiel_pairs import (
    ProielNoun,
    SentenceInfo,
    WordNet,
    default_sparql_endpoint,
    get_english_lemma_names_by_synset,
    load_latin_wordnet,
    load_princeton_wordnet,
    load_proiel_nouns,
    merge_spelling_variants,
)

sample_dir: str = os.path.join(os.path.abspath(".."), "data", "alignment_check")
template_path: str = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "alignment_check_template.html"
)
judgment_column_names: list[str] = [
    "alignment_judgment",
    "sense_judgment",
    "fitting_synsets",
    "wrong_selected_synsets",
    "correct_selected_count",
    "correct_english",
    "comment",
]


def find_located_noun_tokens(
    proiel_text: str,
    sentences_by_id: dict[str, SentenceInfo],
    key_by_proiel_lemma: dict[str, str],
) -> tuple[list[dict], list[ParallelSentence]]:
    """All noun tokens of the given lemmata in one PROIEL text that can be located in the parallel text."""
    proiel_tokens: list[tuple[tuple[str, int], str]] = [
        ((sentence_id, token.token_id), token.form)
        for sentence_id, sentence_info in sentences_by_id.items()
        if sentence_info.proiel_text == proiel_text
        for token in sentence_info.tokens
    ]
    noun_keys: dict[tuple[str, int], tuple[str, str]] = {
        (sentence_id, token.token_id): (key_by_proiel_lemma[token.lemma], token.form)
        for sentence_id, sentence_info in sentences_by_id.items()
        if sentence_info.proiel_text == proiel_text
        for token in sentence_info.tokens
        if token.lemma in key_by_proiel_lemma and token.part_of_speech == "NOUN"
    }
    parallel_sentences: list[ParallelSentence] = load_parallel_sentences(
        os.path.join(parallel_text_dir, parallel_file_by_proiel_text[proiel_text])
    )
    parallel_words, locations = load_parallel_words(parallel_sentences)
    token_keys, forms = merge_enclitics(
        [key for key, _ in proiel_tokens],
        [normalize_form(form) for _, form in proiel_tokens],
    )
    parallel_position_by_proiel_position: dict[int, int] = locate_tokens(
        forms, [form for form, _ in parallel_words]
    )
    located_tokens: list[dict] = []
    for proiel_position, token_key in enumerate(token_keys):
        if (
            token_key not in noun_keys
            or proiel_position not in parallel_position_by_proiel_position
        ):
            continue
        parallel_position: int = parallel_position_by_proiel_position[proiel_position]
        sentence_index, latin_position = locations[parallel_position]
        lemma_key, form = noun_keys[token_key]
        located_tokens.append(
            {
                "token_key": token_key,
                "lemma_key": lemma_key,
                "form": form,
                "english_words": parallel_words[parallel_position][1],
                "sentence_index": sentence_index,
                "latin_position": latin_position,
            }
        )
    return located_tokens, parallel_sentences


def draw_sample(
    located_tokens: list[dict], tokens_per_text: int, random_generator: random.Random
) -> list[dict]:
    """Random order, then at most one token per PROIEL sentence and per parallel sentence."""
    shuffled_tokens: list[dict] = located_tokens[:]
    random_generator.shuffle(shuffled_tokens)
    used_proiel_sentences: set[str] = set()
    used_parallel_sentences: set[int] = set()
    sample: list[dict] = []
    for token in shuffled_tokens:
        if (
            token["token_key"][0] in used_proiel_sentences
            or token["sentence_index"] in used_parallel_sentences
        ):
            continue
        used_proiel_sentences.add(token["token_key"][0])
        used_parallel_sentences.add(token["sentence_index"])
        sample.append(token)
        if len(sample) == tokens_per_text:
            break
    return sample


def describe_synset(
    synset: str, wordnet: WordNet, english_lemma_names_by_synset: dict[str, list[str]]
) -> dict:
    return {
        "id": synset,
        "names": english_lemma_names_by_synset.get(synset, []),
        "gloss": wordnet.gloss_by_synset.get(synset, ""),
    }


def main():
    argument_parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    argument_parser.add_argument(
        "--tokens-per-text",
        type=int,
        default=50,
        help="sample size per text (default: 50)",
    )
    argument_parser.add_argument(
        "--seed", type=int, default=1, help="random seed (default: 1)"
    )
    argument_parser.add_argument(
        "--minimum-frequency",
        type=int,
        default=10,
        help="minimum PROIEL frequency of the sampled noun lemmata (default: 10)",
    )
    argument_parser.add_argument("--sparql-endpoint", default=default_sparql_endpoint)
    arguments = argument_parser.parse_args()

    nouns_by_proiel_lemma, sentences_by_id = load_proiel_nouns(False)
    wordnet: WordNet = load_latin_wordnet(arguments.sparql_endpoint, False)
    princeton_wordnet = load_princeton_wordnet()
    english_lemma_names_by_synset: dict[str, list[str]] = (
        get_english_lemma_names_by_synset(princeton_wordnet)
    )
    for synset in princeton_wordnet.all_synsets("n"):
        wordnet.gloss_by_synset.setdefault(
            f"{synset.offset():08d}-n", synset.definition()
        )
    nouns_by_key: dict[str, ProielNoun] = merge_spelling_variants(
        nouns_by_proiel_lemma, wordnet
    )
    key_by_proiel_lemma: dict[str, str] = {
        proiel_lemma: key
        for key, noun in nouns_by_key.items()
        if noun.frequency >= arguments.minimum_frequency
        and key in wordnet.synsets_by_lemma
        for proiel_lemma in noun.proiel_lemmata
    }

    random_generator: random.Random = random.Random(arguments.seed)
    sample_items: list[dict] = []
    population_size_by_text: dict[str, int] = dict()
    for proiel_text in parallel_file_by_proiel_text:
        located_tokens, parallel_sentences = find_located_noun_tokens(
            proiel_text, sentences_by_id, key_by_proiel_lemma
        )
        population_size_by_text[proiel_text] = len(located_tokens)
        for token in draw_sample(
            located_tokens, arguments.tokens_per_text, random_generator
        ):
            parallel_sentence: ParallelSentence = parallel_sentences[
                token["sentence_index"]
            ]
            sentence_id, token_id = token["token_key"]
            lemma_synsets: set[str] = wordnet.synsets_by_lemma[token["lemma_key"]]
            selected_synsets: list[str] = (
                select_synsets(
                    token["english_words"],
                    lemma_synsets,
                    english_lemma_names_by_synset,
                    princeton_wordnet,
                )
                if (token["english_words"])
                else []
            )
            status: str = (
                TranslationStatus.not_aligned
                if not token["english_words"]
                else (
                    TranslationStatus.matched
                    if selected_synsets
                    else TranslationStatus.no_matching_synset
                )
            )
            sample_items.append(
                {
                    "sample_id": f"{proiel_text}-{len([item for item in sample_items if item['text'] == proiel_text]) + 1:03d}",
                    "text": proiel_text,
                    "source": sentences_by_id[sentence_id].source,
                    "proiel_sentence_id": sentence_id,
                    "token_id": token_id,
                    "lemma": nouns_by_key[token["lemma_key"]].proiel_lemma,
                    "form": token["form"],
                    "proiel_sentence_text": sentences_by_id[sentence_id].text,
                    "parallel_document_id": parallel_sentence.document_id,
                    "latin_forms": parallel_sentence.latin_forms,
                    "english_forms": parallel_sentence.english_forms,
                    "alignment": parallel_sentence.english_positions_by_latin_position,
                    "target_latin_position": token["latin_position"],
                    "translation_status": status,
                    "aligned_english": " ".join(token["english_words"]),
                    "selected_synsets": [
                        describe_synset(synset, wordnet, english_lemma_names_by_synset)
                        for synset in selected_synsets
                    ],
                    "other_synsets": [
                        describe_synset(synset, wordnet, english_lemma_names_by_synset)
                        for synset in sorted(lemma_synsets - set(selected_synsets))
                    ],
                }
            )

    os.makedirs(sample_dir, exist_ok=True)
    file_stem: str = f"sample_{arguments.tokens_per_text}_per_text_seed{arguments.seed}"
    tsv_column_names: list[str] = [
        "sample_id",
        "text",
        "source",
        "proiel_sentence_id",
        "token_id",
        "lemma",
        "form",
        "translation_status",
        "aligned_english",
        "selected_synsets",
        "selected_count",
        "proiel_sentence_text",
    ] + judgment_column_names
    tsv_path: str = os.path.join(sample_dir, file_stem + ".tsv")
    with open(tsv_path, "w", encoding="utf8", newline="") as tsv_file:
        writer = csv.writer(tsv_file, delimiter="\t")
        writer.writerow(tsv_column_names)
        for item in sample_items:
            writer.writerow(
                [item[column] for column in tsv_column_names[:9]]
                + [
                    " | ".join(
                        f"{synset['id']}: {synset['gloss']}"
                        for synset in item["selected_synsets"]
                    ),
                    len(item["selected_synsets"]),
                    item["proiel_sentence_text"],
                ]
                + [""] * len(judgment_column_names)
            )
    html_path: str = os.path.join(sample_dir, file_stem + ".html")
    page_data: dict = {
        "file_stem": file_stem,
        "tsv_column_names": tsv_column_names,
        "items": sample_items,
    }
    template: str = open(template_path, encoding="utf8").read()
    with open(html_path, "w", encoding="utf8") as html_file:
        html_file.write(
            template.replace(
                "/*SAMPLE_DATA*/null", json.dumps(page_data, ensure_ascii=False)
            )
        )

    status_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for item in sample_items:
        status_counts[item["text"]][item["translation_status"]] += 1
    for proiel_text, population_size in population_size_by_text.items():
        print(
            f"{proiel_text}: {population_size} located noun tokens, sampled "
            f"{sum(status_counts[proiel_text].values())}: {dict(status_counts[proiel_text])}"
        )
    print("Written:", tsv_path, html_path, sep="\n  ")


if __name__ == "__main__":
    main()
