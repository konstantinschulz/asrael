"""
Evaluates the manual check of the Dynamic Lexicon word alignment and of the translation-based synset selection
(see alignment_check_sample.py), and compares the selection with baselines that use the WordNet glosses instead of
(or in addition to) the synsets' English lemma names.

Gold standard: the 'fitting_synsets' column of the judged TSV (all synsets of the Latin lemma that fit the token in
context). The synset inventories, the English units and the word alignment are read from the HTML check page.

Methods (each predicts a set of synsets of the Latin lemma for a token, or abstains with an empty set):
- translation_lemma_names: the method under test; synsets that have an aligned English word as a lemma name
- aligned_word_in_definition: synsets whose definition contains an aligned English content word (base forms)
- aligned_word_in_definition_or_examples: the same, with the PWN usage examples added to the definition
- translation_lemma_names_or_definition: union of translation_lemma_names and aligned_word_in_definition
- sentence_lesk: simplified Lesk; the synsets whose signature (lemma names, definition, examples) shares the most
  content words with the whole English unit (ties: all tied synsets; no overlap: abstain); needs no word alignment
- translation_then_lesk: translation_lemma_names, ties among several selected synsets broken by sentence_lesk;
  sentence_lesk if the translation selects nothing
- english_first_sense: the synset of the Latin lemma with the highest SemCor frequency (sum of its PWN lemma counts);
  needs no translation at all
- translation_then_first_sense: among the synsets selected by the translation, the most frequent one in SemCor
- all_synsets: every synset of the lemma (no disambiguation; upper bound of recall)

Run from the python/ folder:
.conda/bin/python alignment_check_evaluation.py ../data/alignment_check_sample_50_per_text_seed1_judged.tsv
"""

import argparse
import csv
import json
import math
import os
import re
from collections import Counter, defaultdict

from wordnet_proiel_pairs import load_princeton_wordnet

default_page_path: str = os.path.join(
    os.path.abspath(".."), "alignment_check", "sample_50_per_text_seed1.html"
)
default_preannotation_path: str = os.path.join(
    "..", "data", "alignment_check", "sample_50_per_text_seed1_preannotated.tsv"
)
# located noun tokens per text (frequency >= 10), printed by alignment_check_sample.py; used for stratified estimates
population_size_by_text: dict[str, int] = {
    "caes-gal": 5100,
    "cic-att": 4240,
    "latin-nt": 15677,
}
alignment_values_correct_strict: set[str] = {
    "correct",
    "correctly_unaligned",
    "many_to_one",
}
alignment_values_correct_lenient: set[str] = alignment_values_correct_strict | {
    "partial"
}
english_stopwords: set[str] = set(
    """a about above after again against all am an and any are as at be because been before
being below between both but by can could did do does doing down during each few for from further had has have having he
her here hers herself him himself his how i if in into is it its itself just me more most my myself no nor not now of off
on once only or other our ours ourselves out over own same she should so some such than that the their theirs them
themselves then there these they this those through to too under until up very was we were what when where which while
who whom why will with would you your yours yourself yourselves shall unto thee thou thy ye hath let also one upon may
said says say us something someone used especially usually""".split()
)


def wilson_interval(
    successes: int, trials: int, z_value: float = 1.96
) -> tuple[float, float]:
    if trials == 0:
        return 0.0, 0.0
    proportion: float = successes / trials
    denominator: float = 1 + z_value**2 / trials
    center: float = (proportion + z_value**2 / (2 * trials)) / denominator
    half_width: float = (
        z_value
        * math.sqrt(
            proportion * (1 - proportion) / trials + z_value**2 / (4 * trials**2)
        )
        / denominator
    )
    return center - half_width, center + half_width


def format_proportion(successes: int, trials: int) -> str:
    lower_bound, upper_bound = wilson_interval(successes, trials)
    return (
        f"{successes}/{trials} = {successes / trials:.1%} [{lower_bound:.1%}, {upper_bound:.1%}]"
        if trials
        else "-"
    )


def stratified_estimate(
    successes_by_text: dict[str, int], trials_by_text: dict[str, int]
) -> str:
    """Population-weighted proportion over the texts, with a normal-approximation 95% interval."""
    total_population: int = sum(
        population_size_by_text[text] for text in trials_by_text
    )
    estimate: float = 0.0
    variance: float = 0.0
    for text, trials in trials_by_text.items():
        weight: float = population_size_by_text[text] / total_population
        proportion: float = successes_by_text.get(text, 0) / trials
        estimate += weight * proportion
        variance += weight**2 * proportion * (1 - proportion) / trials
    return f"{estimate:.1%} ± {1.96 * math.sqrt(variance):.1%}"


def cohen_kappa(first_labels: list[str], second_labels: list[str]) -> float:
    item_count: int = len(first_labels)
    observed_agreement: float = (
        sum(first == second for first, second in zip(first_labels, second_labels))
        / item_count
    )
    first_counter, second_counter = Counter(first_labels), Counter(second_labels)
    expected_agreement: float = (
        sum(first_counter[label] * second_counter[label] for label in first_counter)
        / item_count**2
    )
    return (
        (observed_agreement - expected_agreement) / (1 - expected_agreement)
        if expected_agreement < 1
        else 1.0
    )


def split_synset_list(value: str) -> set[str]:
    return {synset.strip() for synset in value.split(",") if synset.strip()}


def get_word_forms(text: str, princeton_wordnet) -> set[str]:
    """Lower-cased content words and their WordNet base forms (all parts of speech)."""
    word_forms: set[str] = set()
    for word in re.findall(r"[a-z]+", text.lower()):
        if word in english_stopwords or len(word) < 3:
            continue
        word_forms.add(word)
        for part_of_speech in "nvar":
            word_forms |= {
                base_form
                for base_form in princeton_wordnet._morphy(word, part_of_speech)
                if base_form not in english_stopwords
            }
    return word_forms


class TokenData:
    """One judged token with everything the methods need."""

    def __init__(self, judged_row: dict, page_item: dict, princeton_wordnet):
        self.sample_id: str = judged_row["sample_id"]
        self.text: str = judged_row["text"]
        self.alignment_judgment: str = judged_row["alignment_judgment"]
        self.sense_judgment: str = judged_row["sense_judgment"]
        self.fitting_synsets: set[str] = split_synset_list(
            judged_row["fitting_synsets"]
        )
        self.selected_synsets: set[str] = {
            synset["id"] for synset in page_item["selected_synsets"]
        }
        all_synset_descriptions: list[dict] = (
            page_item["selected_synsets"] + page_item["other_synsets"]
        )
        self.lemma_synsets: set[str] = {
            synset["id"] for synset in all_synset_descriptions
        }
        self.aligned_english: str = page_item["aligned_english"]
        self.english_unit: str = " ".join(page_item["english_forms"])
        self.princeton_synset_by_id: dict = {
            synset_id: princeton_wordnet.synset_from_pos_and_offset(
                "n", int(synset_id[:8])
            )
            for synset_id in self.lemma_synsets
        }
        self.definition_forms_by_synset: dict[str, set[str]] = {
            synset_id: get_word_forms(princeton_synset.definition(), princeton_wordnet)
            for synset_id, princeton_synset in self.princeton_synset_by_id.items()
        }
        self.example_forms_by_synset: dict[str, set[str]] = {
            synset_id: get_word_forms(
                " ".join(princeton_synset.examples()), princeton_wordnet
            )
            for synset_id, princeton_synset in self.princeton_synset_by_id.items()
        }
        self.lemma_name_forms_by_synset: dict[str, set[str]] = {
            synset_id: get_word_forms(
                " ".join(princeton_synset.lemma_names()).replace("_", " "),
                princeton_wordnet,
            )
            for synset_id, princeton_synset in self.princeton_synset_by_id.items()
        }
        self.semcor_frequency_by_synset: dict[str, int] = {
            synset_id: sum(lemma.count() for lemma in princeton_synset.lemmas())
            for synset_id, princeton_synset in self.princeton_synset_by_id.items()
        }
        self.aligned_english_forms: set[str] = get_word_forms(
            self.aligned_english, princeton_wordnet
        )
        self.english_unit_forms: set[str] = get_word_forms(
            self.english_unit, princeton_wordnet
        )


def select_maximum(score_by_synset: dict[str, int]) -> set[str]:
    """All synsets with the highest positive score; empty if no synset scores above zero."""
    best_score: int = max(score_by_synset.values(), default=0)
    return (
        {synset for synset, score in score_by_synset.items() if score == best_score}
        if best_score > 0
        else set()
    )


def predict_sentence_lesk(token: TokenData, candidate_synsets: set[str]) -> set[str]:
    return select_maximum(
        {
            synset: len(
                token.english_unit_forms
                & (
                    token.definition_forms_by_synset[synset]
                    | token.example_forms_by_synset[synset]
                    | token.lemma_name_forms_by_synset[synset]
                )
            )
            for synset in candidate_synsets
        }
    )


def predict(method: str, token: TokenData) -> set[str]:
    if method == "translation_lemma_names":
        return token.selected_synsets
    if method == "aligned_word_in_definition":
        return {
            synset
            for synset in token.lemma_synsets
            if token.aligned_english_forms & token.definition_forms_by_synset[synset]
        }
    if method == "aligned_word_in_definition_or_examples":
        return {
            synset
            for synset in token.lemma_synsets
            if token.aligned_english_forms
            & (
                token.definition_forms_by_synset[synset]
                | token.example_forms_by_synset[synset]
            )
        }
    if method == "translation_lemma_names_or_definition":
        return token.selected_synsets | predict("aligned_word_in_definition", token)
    if method == "sentence_lesk":
        return predict_sentence_lesk(token, token.lemma_synsets)
    if method == "translation_then_lesk":
        if len(token.selected_synsets) == 1:
            return token.selected_synsets
        if token.selected_synsets:
            return (
                predict_sentence_lesk(token, token.selected_synsets)
                or token.selected_synsets
            )
        return predict_sentence_lesk(token, token.lemma_synsets)
    if method == "english_first_sense":
        return select_maximum(token.semcor_frequency_by_synset)
    if method == "translation_then_first_sense":
        return (
            select_maximum(
                {
                    synset: token.semcor_frequency_by_synset[synset]
                    for synset in token.selected_synsets
                }
            )
            or token.selected_synsets
        )
    if method == "all_synsets":
        return token.lemma_synsets
    raise ValueError(method)


method_names: list[str] = [
    "translation_lemma_names",
    "aligned_word_in_definition",
    "aligned_word_in_definition_or_examples",
    "translation_lemma_names_or_definition",
    "sentence_lesk",
    "translation_then_lesk",
    "english_first_sense",
    "translation_then_first_sense",
    "all_synsets",
]


def evaluate_method(method: str, tokens: list[TokenData]) -> dict:
    """
    coverage: tokens with a prediction; token precision/recall: a fitting synset is among the predicted ones (the
    'correct_selected' criterion); expected accuracy: probability that one synset drawn at random from the prediction
    fits (abstention counts as wrong); synset precision/recall: over all predicted and all fitting synsets.
    """
    predicted_token_count = hit_token_count = 0
    expected_correct_sum: float = 0.0
    predicted_synset_count = correct_synset_count = fitting_synset_count = (
        single_prediction_count
    ) = 0
    for token in tokens:
        predicted_synsets: set[str] = predict(method, token)
        correct_synsets: set[str] = predicted_synsets & token.fitting_synsets
        fitting_synset_count += len(token.fitting_synsets)
        if not predicted_synsets:
            continue
        predicted_token_count += 1
        hit_token_count += bool(correct_synsets)
        single_prediction_count += len(predicted_synsets) == 1
        expected_correct_sum += len(correct_synsets) / len(predicted_synsets)
        predicted_synset_count += len(predicted_synsets)
        correct_synset_count += len(correct_synsets)
    synset_precision: float = (
        correct_synset_count / predicted_synset_count if predicted_synset_count else 0.0
    )
    synset_recall: float = (
        correct_synset_count / fitting_synset_count if fitting_synset_count else 0.0
    )
    return {
        "method": method,
        "tokens": len(tokens),
        "coverage": predicted_token_count / len(tokens),
        "token_precision": hit_token_count / predicted_token_count
        if predicted_token_count
        else 0.0,
        "token_recall": hit_token_count / len(tokens),
        "token_hits": hit_token_count,
        "predicted_tokens": predicted_token_count,
        "expected_accuracy": expected_correct_sum / len(tokens),
        "single_synset_share": single_prediction_count / predicted_token_count
        if predicted_token_count
        else 0.0,
        "synsets_per_prediction": predicted_synset_count / predicted_token_count
        if predicted_token_count
        else 0.0,
        "synset_precision": synset_precision,
        "synset_recall": synset_recall,
        "synset_f1": 2
        * synset_precision
        * synset_recall
        / (synset_precision + synset_recall)
        if synset_precision + synset_recall
        else 0.0,
    }


def check_consistency(
    judged_rows: list[dict], page_item_by_id: dict[str, dict]
) -> list[str]:
    problems: list[str] = []
    for row in judged_rows:
        selected_synsets: set[str] = {
            synset["id"]
            for synset in page_item_by_id[row["sample_id"]]["selected_synsets"]
        }
        lemma_synsets: set[str] = selected_synsets | {
            synset["id"]
            for synset in page_item_by_id[row["sample_id"]]["other_synsets"]
        }
        fitting_synsets: set[str] = split_synset_list(row["fitting_synsets"])
        expected_sense_judgment: str = (
            "correct_selected"
            if selected_synsets & fitting_synsets
            else (
                "only_wrong_selected"
                if selected_synsets
                else ("fitting_synset_missed" if fitting_synsets else "no_synset_fits")
            )
        )
        if fitting_synsets - lemma_synsets:
            problems.append(
                f"{row['sample_id']}: fitting synsets not of the lemma: {fitting_synsets - lemma_synsets}"
            )
        if row["sense_judgment"] != expected_sense_judgment:
            problems.append(
                f"{row['sample_id']}: sense judgment {row['sense_judgment']}, "
                f"synset columns imply {expected_sense_judgment}"
            )
        if split_synset_list(
            row["wrong_selected_synsets"]
        ) != selected_synsets - fitting_synsets or int(
            row["correct_selected_count"] or 0
        ) != len(selected_synsets & fitting_synsets):
            problems.append(
                f"{row['sample_id']}: wrong_selected_synsets/correct_selected_count do not match"
            )
    return problems


def print_table(header: list[str], rows: list[list]) -> None:
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join("---" for _ in header) + "|")
    for row in rows:
        print("| " + " | ".join(str(cell) for cell in row) + " |")
    print()


def main():
    argument_parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    argument_parser.add_argument("judged_tsv_path")
    argument_parser.add_argument("--page-path", default=default_page_path)
    argument_parser.add_argument(
        "--preannotation-path",
        default=default_preannotation_path,
        help="pre-annotated TSV, to measure how much the manual correction changed",
    )
    arguments = argument_parser.parse_args()

    judged_rows: list[dict] = list(
        csv.DictReader(open(arguments.judged_tsv_path, encoding="utf8"), delimiter="\t")
    )
    page_html: str = open(arguments.page_path, encoding="utf8").read()
    page_data: dict = json.loads(
        re.search(r"(\{\"file_stem\".*?\});?\s*\n", page_html).group(1)
    )
    page_item_by_id: dict[str, dict] = {
        item["sample_id"]: item for item in page_data["items"]
    }
    texts: list[str] = sorted({row["text"] for row in judged_rows})

    print("## Consistency of the judged TSV\n")
    print(
        "\n".join(check_consistency(judged_rows, page_item_by_id)) or "no problems",
        end="\n\n",
    )

    print("## Alignment\n")
    alignment_values: list[str] = [
        value
        for value, _ in Counter(
            row["alignment_judgment"] for row in judged_rows
        ).most_common()
    ]
    print_table(
        ["alignment"] + texts + ["all"],
        [
            [value]
            + [
                sum(
                    row["alignment_judgment"] == value and row["text"] == text
                    for row in judged_rows
                )
                for text in texts
            ]
            + [sum(row["alignment_judgment"] == value for row in judged_rows)]
            for value in alignment_values
        ],
    )
    trials_by_text: dict[str, int] = Counter(row["text"] for row in judged_rows)
    sentence_aligned_rows: list[dict] = [
        row for row in judged_rows if row["alignment_judgment"] != "unit_misaligned"
    ]
    measure_rows: list[list] = []
    for measure_name, correct_values, rows in [
        (
            "strict (correct, correctly_unaligned)",
            alignment_values_correct_strict,
            judged_rows,
        ),
        ("lenient (+ partial)", alignment_values_correct_lenient, judged_rows),
        (
            "sentence alignment correct",
            set(alignment_values) - {"unit_misaligned"},
            judged_rows,
        ),
        (
            "strict, given correct sentence alignment",
            alignment_values_correct_strict,
            sentence_aligned_rows,
        ),
        (
            "lenient, given correct sentence alignment",
            alignment_values_correct_lenient,
            sentence_aligned_rows,
        ),
    ]:
        successes_by_text: Counter[str] = Counter(
            row["text"] for row in rows if row["alignment_judgment"] in correct_values
        )
        rows_by_text: Counter[str] = Counter(row["text"] for row in rows)
        measure_rows.append(
            [measure_name]
            + [
                format_proportion(successes_by_text[text], rows_by_text[text])
                for text in texts
            ]
            + [
                format_proportion(sum(successes_by_text.values()), len(rows)),
                stratified_estimate(successes_by_text, rows_by_text),
            ]
        )
    print_table(
        ["measure"] + texts + ["all (sample)", "all (population-weighted)"],
        measure_rows,
    )

    print("## Sense judgments (translation_lemma_names)\n")
    sense_values: list[str] = [
        "correct_selected",
        "only_wrong_selected",
        "fitting_synset_missed",
        "no_synset_fits",
    ]
    print_table(
        ["sense"] + texts + ["all"],
        [
            [value]
            + [
                sum(
                    row["sense_judgment"] == value and row["text"] == text
                    for row in judged_rows
                )
                for text in texts
            ]
            + [sum(row["sense_judgment"] == value for row in judged_rows)]
            for value in sense_values
        ],
    )
    print_table(
        ["alignment \\ sense"] + sense_values,
        [
            [alignment_value]
            + [
                sum(
                    row["alignment_judgment"] == alignment_value
                    and row["sense_judgment"] == sense_value
                    for row in judged_rows
                )
                for sense_value in sense_values
            ]
            for alignment_value in alignment_values
        ],
    )
    precision_rows: list[list] = []
    for subset_name, rows in [
        ("all tokens", judged_rows),
        (
            "alignment correct (strict)",
            [
                row
                for row in judged_rows
                if row["alignment_judgment"] in alignment_values_correct_strict
            ],
        ),
    ]:
        selected_rows: list[dict] = [
            row for row in rows if int(row["selected_count"]) > 0
        ]
        precision_rows.append(
            [subset_name]
            + [
                format_proportion(
                    sum(
                        row["sense_judgment"] == "correct_selected"
                        for row in selected_rows
                        if row["text"] == text
                    ),
                    sum(row["text"] == text for row in selected_rows),
                )
                for text in texts
            ]
            + [
                format_proportion(
                    sum(
                        row["sense_judgment"] == "correct_selected"
                        for row in selected_rows
                    ),
                    len(selected_rows),
                )
            ]
        )
    print(
        "Token precision (a fitting synset among the selected ones, of all tokens with a selection):\n"
    )
    print_table(["subset"] + texts + ["all"], precision_rows)

    princeton_wordnet = load_princeton_wordnet()
    tokens: list[TokenData] = [
        TokenData(row, page_item_by_id[row["sample_id"]], princeton_wordnet)
        for row in judged_rows
    ]
    lemma_synset_counts: list[int] = [len(token.lemma_synsets) for token in tokens]
    fitting_synset_counts: list[int] = [len(token.fitting_synsets) for token in tokens]
    print(
        f"Synsets per lemma (token average): {sum(lemma_synset_counts) / len(tokens):.2f}; fitting synsets per token: "
        f"{sum(fitting_synset_counts) / len(tokens):.2f}; tokens without any fitting synset: "
        f"{sum(count == 0 for count in fitting_synset_counts)}; random-synset accuracy: "
        f"{sum(len(token.fitting_synsets) / len(token.lemma_synsets) for token in tokens) / len(tokens):.1%}\n"
    )

    print("## Methods compared with the gold fitting synsets\n")
    metric_names: list[str] = [
        "coverage",
        "token_precision",
        "token_recall",
        "expected_accuracy",
        "single_synset_share",
        "synsets_per_prediction",
        "synset_precision",
        "synset_recall",
        "synset_f1",
    ]
    for subset_name, subset_tokens in [
        ("all 150 tokens", tokens),
        (
            "tokens with a correct sentence alignment",
            [
                token
                for token in tokens
                if token.alignment_judgment != "unit_misaligned"
            ],
        ),
        (
            "tokens with a strictly correct alignment",
            [
                token
                for token in tokens
                if token.alignment_judgment in alignment_values_correct_strict
            ],
        ),
    ]:
        print(f"### {subset_name} (n = {len(subset_tokens)})\n")
        result_rows: list[list] = []
        for method in method_names:
            result: dict = evaluate_method(method, subset_tokens)
            result_rows.append(
                [method]
                + [
                    f"{result[name]:.2f}"
                    if name == "synsets_per_prediction"
                    else f"{result[name]:.1%}"
                    for name in metric_names
                ]
            )
        print_table(["method"] + metric_names, result_rows)
        translation_result, gloss_result = (
            evaluate_method(method, subset_tokens)
            for method in ["translation_lemma_names", "aligned_word_in_definition"]
        )
        print(
            f"token recall with 95% interval: translation_lemma_names "
            f"{format_proportion(translation_result['token_hits'], len(subset_tokens))}, aligned_word_in_definition "
            f"{format_proportion(gloss_result['token_hits'], len(subset_tokens))}\n"
        )

    print(
        "## Paired comparison: translation_lemma_names vs. aligned_word_in_definition (hit = fitting synset predicted)\n"
    )
    paired_counts: Counter[tuple[bool, bool]] = Counter(
        (
            bool(predict("translation_lemma_names", token) & token.fitting_synsets),
            bool(predict("aligned_word_in_definition", token) & token.fitting_synsets),
        )
        for token in tokens
    )
    print_table(
        ["", "definition hit", "definition miss"],
        [
            [
                "lemma names hit",
                paired_counts[(True, True)],
                paired_counts[(True, False)],
            ],
            [
                "lemma names miss",
                paired_counts[(False, True)],
                paired_counts[(False, False)],
            ],
        ],
    )
    discordant_first, discordant_second = (
        paired_counts[(True, False)],
        paired_counts[(False, True)],
    )
    if discordant_first + discordant_second:
        # exact two-sided McNemar test (binomial test on the discordant pairs)
        discordant_total: int = discordant_first + discordant_second
        smaller_count: int = min(discordant_first, discordant_second)
        p_value: float = min(
            1.0,
            2
            * sum(
                math.comb(discordant_total, count) for count in range(smaller_count + 1)
            )
            / 2**discordant_total,
        )
        print(f"exact McNemar test: p = {p_value:.2g}\n")
    print(
        "Tokens hit only by the definition baseline:",
        ", ".join(
            f"{token.sample_id} ({token.aligned_english})"
            for token in tokens
            if not token.selected_synsets & token.fitting_synsets
            and predict("aligned_word_in_definition", token) & token.fitting_synsets
        )
        or "none",
        end="\n\n",
    )

    if os.path.exists(arguments.preannotation_path):
        print("## Agreement of the pre-annotation with the corrected annotation\n")
        preannotated_row_by_id: dict[str, dict] = {
            row["sample_id"]: row
            for row in csv.DictReader(
                open(arguments.preannotation_path, encoding="utf8"), delimiter="\t"
            )
        }
        for column in ["alignment_judgment", "sense_judgment", "fitting_synsets"]:
            corrected_labels: list[str] = [
                row[column]
                if column != "fitting_synsets"
                else ",".join(sorted(split_synset_list(row[column])))
                for row in judged_rows
            ]
            preannotated_labels: list[str] = [
                preannotated_row_by_id[row["sample_id"]][column]
                if column != "fitting_synsets"
                else ",".join(
                    sorted(
                        split_synset_list(
                            preannotated_row_by_id[row["sample_id"]][column]
                        )
                    )
                )
                for row in judged_rows
            ]
            agreement_count: int = sum(
                first == second
                for first, second in zip(corrected_labels, preannotated_labels)
            )
            kappa_text: str = (
                ""
                if column == "fitting_synsets"
                else f", Cohen's kappa {cohen_kappa(corrected_labels, preannotated_labels):.2f}"
            )
            print(
                f"- {column}: {format_proportion(agreement_count, len(judged_rows))}{kappa_text}; changed: "
                + ", ".join(
                    row["sample_id"]
                    for row, first, second in zip(
                        judged_rows, corrected_labels, preannotated_labels
                    )
                    if first != second
                )
            )
        print()


if __name__ == "__main__":
    main()
