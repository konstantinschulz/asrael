# Translation alignment check

Manual evaluation of how well the word-aligned Latin–English texts of the
Perseus Dynamic Lexicon (Bamman & Crane 2009) can select WordNet senses for
PROIEL noun tokens. The sample has 150 tokens: 50 each from Caesar (*Bellum
Gallicum*), Cicero (*Ad Atticum*) and the Vulgate, drawn with seed 1.

## Files

| File | What it is |
| --- | --- |
| `sample_50_per_text_seed1.html` | Offline annotation interface. Open it in a browser and use "Import TSV" to load one of the TSVs below. Judgments are kept in the browser's localStorage; "Download TSV" exports them. |
| `sample_50_per_text_seed1.tsv` | The blank sample: tokens, aligned English, selected synsets, empty judgment columns. |
| `sample_50_per_text_seed1_preannotated.tsv` | Automatic pre-annotation by an LLM (Claude Opus 5.5 with `medium` reasoning), made to speed up manual work. Comments starting with `[auto]` come from it. |
| `sample_50_per_text_seed1_judged.tsv` | **Gold standard:** the pre-annotation after full manual review and correction. |
| `evaluation.md` | Metrics computed from the gold standard: alignment accuracy, sense precision and recall, baselines, and agreement with the pre-annotation. |

## Code (in `python/`)

| Script | Purpose |
| --- | --- |
| `parallel_translation.py` | Maps PROIEL tokens onto the Dynamic Lexicon and selects synsets by the English lemma names. |
| `alignment_check_sample.py` | Draws the sample and writes the TSV and the HTML interface. |
| `alignment_check_template.html` | Template for the interface. |
| `alignment_check_evaluation.py` | Computes `evaluation.md` from the judged TSV. |

The Dynamic Lexicon XML files are expected in `data/dynamic_lexicon/`. They aren't
in the repository because of their size (144 MB); get them from
github.com/PerseusDL/dynamic-lexicon (data/auto-aligned-parallel-txts/latinParallelText).

## Reproduce

Run from `python/`:

    python alignment_check_sample.py --tokens-per-text 50 --seed 1
    .conda/bin/python alignment_check_evaluation.py ../data/alignment_check/sample_50_per_text_seed1_judged.tsv > ../data/alignment_check/evaluation.md

`alignment_check_sample.py` needs the LiLa Latin WordNet in GraphDB
(`localhost:7200`, repository `LatinWordNet`). The evaluation needs NLTK's
`wordnet31` corpus.

## Annotation guidelines (short)

- **Alignment:** `correct`, `partial`, `wrong`, `missed`, `correctly_unaligned`,
  `many_to_one` (all Latin words of a multiword unit aligned) or
  `unit_misaligned` (the sentence alignment failed). Articles and possessives
  added by the translator are tolerated.
- **Sense:** a synset "fits" if a lexicographer would accept it as the best
  available sense in context. The sense judgment follows from the selected and
  the fitting synsets: `correct_selected`, `only_wrong_selected`,
  `fitting_synset_missed` or `no_synset_fits`.

The full guidelines are in the docstring of `python/alignment_check_sample.py`.
