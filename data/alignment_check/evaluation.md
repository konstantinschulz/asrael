## Consistency of the judged TSV

no problems

## Alignment

| alignment | caes-gal | cic-att | latin-nt | all |
|---|---|---|---|---|
| correct | 33 | 38 | 35 | 106 |
| partial | 8 | 5 | 4 | 17 |
| unit_misaligned | 5 | 1 | 9 | 15 |
| missed | 4 | 1 | 1 | 6 |
| correctly_unaligned | 0 | 3 | 1 | 4 |
| wrong | 0 | 2 | 0 | 2 |

| measure | caes-gal | cic-att | latin-nt | all (sample) | all (population-weighted) |
|---|---|---|---|---|---|
| strict (correct, correctly_unaligned) | 33/50 = 66.0% [52.2%, 77.6%] | 41/50 = 82.0% [69.2%, 90.2%] | 36/50 = 72.0% [58.3%, 82.5%] | 110/150 = 73.3% [65.7%, 79.8%] | 72.5% ± 8.4% |
| lenient (+ partial) | 41/50 = 82.0% [69.2%, 90.2%] | 46/50 = 92.0% [81.2%, 96.8%] | 40/50 = 80.0% [67.0%, 88.8%] | 127/150 = 84.7% [78.0%, 89.6%] | 82.4% ± 7.4% |
| sentence alignment correct | 45/50 = 90.0% [78.6%, 95.7%] | 49/50 = 98.0% [89.5%, 99.6%] | 41/50 = 82.0% [69.2%, 90.2%] | 135/150 = 90.0% [84.2%, 93.8%] | 86.3% ± 6.9% |
| strict, given correct sentence alignment | 33/45 = 73.3% [59.0%, 84.0%] | 41/49 = 83.7% [71.0%, 91.5%] | 36/41 = 87.8% [74.5%, 94.7%] | 110/135 = 81.5% [74.1%, 87.1%] | 84.2% ± 7.0% |
| lenient, given correct sentence alignment | 41/45 = 91.1% [79.3%, 96.5%] | 46/49 = 93.9% [83.5%, 97.9%] | 40/41 = 97.6% [87.4%, 99.6%] | 127/135 = 94.1% [88.7%, 97.0%] | 95.6% ± 3.6% |

## Sense judgments (translation_lemma_names)

| sense | caes-gal | cic-att | latin-nt | all |
|---|---|---|---|---|
| correct_selected | 31 | 27 | 31 | 89 |
| only_wrong_selected | 2 | 1 | 4 | 7 |
| fitting_synset_missed | 17 | 21 | 13 | 51 |
| no_synset_fits | 0 | 1 | 2 | 3 |

| alignment \ sense | correct_selected | only_wrong_selected | fitting_synset_missed | no_synset_fits |
|---|---|---|---|---|
| correct | 81 | 4 | 19 | 2 |
| partial | 7 | 2 | 8 | 0 |
| unit_misaligned | 0 | 1 | 13 | 1 |
| missed | 0 | 0 | 6 | 0 |
| correctly_unaligned | 0 | 0 | 4 | 0 |
| wrong | 1 | 0 | 1 | 0 |

Token precision (a fitting synset among the selected ones, of all tokens with a selection):

| subset | caes-gal | cic-att | latin-nt | all |
|---|---|---|---|---|
| all tokens | 31/33 = 93.9% [80.4%, 98.3%] | 27/28 = 96.4% [82.3%, 99.4%] | 31/35 = 88.6% [74.0%, 95.5%] | 89/96 = 92.7% [85.7%, 96.4%] |
| alignment correct (strict) | 27/29 = 93.1% [78.0%, 98.1%] | 26/26 = 100.0% [87.1%, 100.0%] | 28/30 = 93.3% [78.7%, 98.2%] | 81/85 = 95.3% [88.5%, 98.2%] |

Synsets per lemma (token average): 15.47; fitting synsets per token: 1.37; tokens without any fitting synset: 4; random-synset accuracy: 15.4%

## Methods compared with the gold fitting synsets

### all 150 tokens (n = 150)

| method | coverage | token_precision | token_recall | expected_accuracy | single_synset_share | synsets_per_prediction | synset_precision | synset_recall | synset_f1 |
|---|---|---|---|---|---|---|---|---|---|
| translation_lemma_names | 64.0% | 92.7% | 59.3% | 37.2% | 37.5% | 2.67 | 41.8% | 51.9% | 46.3% |
| aligned_word_in_definition | 39.3% | 30.5% | 12.0% | 6.9% | 49.2% | 2.14 | 15.1% | 9.2% | 11.4% |
| aligned_word_in_definition_or_examples | 58.0% | 69.0% | 40.0% | 18.8% | 29.9% | 3.36 | 25.0% | 35.4% | 29.3% |
| translation_lemma_names_or_definition | 67.3% | 92.1% | 62.0% | 32.4% | 27.7% | 3.56 | 31.9% | 55.8% | 40.6% |
| sentence_lesk | 91.3% | 59.9% | 54.7% | 32.7% | 45.3% | 2.50 | 27.8% | 46.1% | 34.7% |
| translation_then_lesk | 91.3% | 69.3% | 63.3% | 47.0% | 55.5% | 2.01 | 39.3% | 52.4% | 44.9% |
| english_first_sense | 99.3% | 34.9% | 34.7% | 34.3% | 99.3% | 1.01 | 34.7% | 25.2% | 29.2% |
| translation_then_first_sense | 64.0% | 72.9% | 46.7% | 46.3% | 99.0% | 1.01 | 72.2% | 34.0% | 46.2% |
| all_synsets | 100.0% | 97.3% | 97.3% | 15.4% | 1.3% | 15.47 | 8.9% | 100.0% | 16.3% |

token recall with 95% interval: translation_lemma_names 89/150 = 59.3% [51.3%, 66.9%], aligned_word_in_definition 18/150 = 12.0% [7.7%, 18.2%]

### tokens with a correct sentence alignment (n = 135)

| method | coverage | token_precision | token_recall | expected_accuracy | single_synset_share | synsets_per_prediction | synset_precision | synset_recall | synset_f1 |
|---|---|---|---|---|---|---|---|---|---|
| translation_lemma_names | 70.4% | 93.7% | 65.9% | 41.3% | 37.9% | 2.67 | 42.1% | 57.2% | 48.5% |
| aligned_word_in_definition | 43.7% | 30.5% | 13.3% | 7.7% | 49.2% | 2.14 | 15.1% | 10.2% | 12.1% |
| aligned_word_in_definition_or_examples | 63.7% | 69.8% | 44.4% | 20.9% | 30.2% | 3.37 | 25.2% | 39.0% | 30.6% |
| translation_lemma_names_or_definition | 74.1% | 93.0% | 68.9% | 36.0% | 28.0% | 3.58 | 32.1% | 61.5% | 42.2% |
| sentence_lesk | 91.9% | 62.1% | 57.0% | 34.1% | 45.2% | 2.51 | 28.6% | 47.6% | 35.7% |
| translation_then_lesk | 91.9% | 72.6% | 66.7% | 50.0% | 56.5% | 1.97 | 41.8% | 54.5% | 47.3% |
| english_first_sense | 99.3% | 35.8% | 35.6% | 35.2% | 99.3% | 1.01 | 35.6% | 25.7% | 29.8% |
| translation_then_first_sense | 70.4% | 73.7% | 51.9% | 51.5% | 98.9% | 1.01 | 72.9% | 37.4% | 49.5% |
| all_synsets | 100.0% | 97.8% | 97.8% | 16.0% | 1.5% | 15.34 | 9.0% | 100.0% | 16.6% |

token recall with 95% interval: translation_lemma_names 89/135 = 65.9% [57.6%, 73.4%], aligned_word_in_definition 18/135 = 13.3% [8.6%, 20.1%]

### tokens with a strictly correct alignment (n = 110)

| method | coverage | token_precision | token_recall | expected_accuracy | single_synset_share | synsets_per_prediction | synset_precision | synset_recall | synset_f1 |
|---|---|---|---|---|---|---|---|---|---|
| translation_lemma_names | 77.3% | 95.3% | 73.6% | 46.7% | 37.6% | 2.60 | 43.4% | 64.9% | 52.0% |
| aligned_word_in_definition | 48.2% | 26.4% | 12.7% | 7.8% | 52.8% | 2.06 | 12.8% | 9.5% | 10.9% |
| aligned_word_in_definition_or_examples | 70.9% | 69.2% | 49.1% | 23.4% | 32.1% | 3.18 | 25.0% | 41.9% | 31.3% |
| translation_lemma_names_or_definition | 80.9% | 94.4% | 76.4% | 39.9% | 28.1% | 3.48 | 32.3% | 67.6% | 43.7% |
| sentence_lesk | 90.0% | 68.7% | 61.8% | 36.3% | 44.4% | 2.62 | 29.7% | 52.0% | 37.8% |
| translation_then_lesk | 90.0% | 79.8% | 71.8% | 54.5% | 57.6% | 1.90 | 47.3% | 60.1% | 53.0% |
| english_first_sense | 100.0% | 38.2% | 38.2% | 37.7% | 99.1% | 1.01 | 37.8% | 28.4% | 32.4% |
| translation_then_first_sense | 77.3% | 75.3% | 58.2% | 57.7% | 98.8% | 1.01 | 74.4% | 43.2% | 54.7% |
| all_synsets | 100.0% | 98.2% | 98.2% | 16.8% | 0.9% | 13.24 | 10.2% | 100.0% | 18.5% |

token recall with 95% interval: translation_lemma_names 81/110 = 73.6% [64.7%, 81.0%], aligned_word_in_definition 14/110 = 12.7% [7.7%, 20.2%]

## Paired comparison: translation_lemma_names vs. aligned_word_in_definition (hit = fitting synset predicted)

|  | definition hit | definition miss |
|---|---|---|
| lemma names hit | 14 | 75 |
| lemma names miss | 4 | 57 |

exact McNemar test: p = 5.2e-18

Tokens hit only by the definition baseline: caes-gal-007 (line), caes-gal-014 (the territories of), cic-att-011 (life), cic-att-050 (protecting)

## Agreement of the pre-annotation with the corrected annotation

- alignment_judgment: 148/150 = 98.7% [95.3%, 99.6%], Cohen's kappa 0.97; changed: latin-nt-004, latin-nt-050
- sense_judgment: 145/150 = 96.7% [92.4%, 98.6%], Cohen's kappa 0.94; changed: cic-att-019, cic-att-023, cic-att-032, latin-nt-005, latin-nt-015
- fitting_synsets: 130/150 = 86.7% [80.3%, 91.2%]; changed: caes-gal-005, caes-gal-029, cic-att-015, cic-att-019, cic-att-023, cic-att-026, cic-att-032, cic-att-041, cic-att-045, latin-nt-003, latin-nt-005, latin-nt-009, latin-nt-015, latin-nt-023, latin-nt-032, latin-nt-035, latin-nt-041, latin-nt-045, latin-nt-048, latin-nt-050

