# Assignment 2 — Step 2.1: Prepare Dataset

## Input
Download `cmn-eng.zip` from the course-provided ManyThings link. Keep the ZIP unchanged and alongside `prepare_data.py`.

## Required dependency for Traditional-to-Simplified conversion

```bash
python -m pip install opencc-python-reimplemented
```

## Run

```bash
python prepare_data.py --input cmn-eng.zip --output-dir data/processed --seed 42 --chinese-conversion t2s
```

For a quick dependency-free diagnostic run **without** Traditional-to-Simplified conversion:

```bash
python prepare_data.py --input cmn-eng.zip --output-dir data/preview_no_conversion --seed 42 --chinese-conversion none
```

**Do not use unconverted diagnostic results as the formal simplified-Chinese dataset.**

## Output

- `train_full_90.jsonl`: the teacher's 90% training partition (contains both `train` and `val`).
- `train.jsonl`: model training data, after reserving validation samples.
- `val.jsonl`: validation data for checkpoint selection.
- `test.jsonl`: held-out test data.
- `vocab_en.json`, `vocab_zh.json`: train-only tokenizer vocabularies with fixed special IDs.
- `stats.json`: split lengths, sizes, and measured source overlap.
- `config.json`: reproduction configuration.

Each JSONL record includes `en`, `zh`, `en_tokens`, `zh_tokens` and original `source_line`.
The four special tokens have IDs `<PAD>=0`, `<SOS>=1`, `<EOS>=2`, `<UNK>=3`.
The English tokenizer uses lowercased word/punctuation regex matching; the Chinese tokenizer uses Unicode character segmentation. Tokenization is deterministic; vocabularies are learned only from `train.jsonl`.

**Split policy:** row-wise shuffling with `random.Random(42)`; outer training count rounded to 90% of valid data. 10% of outer training (rounded) is reserved for validation. Identical English inputs may appear in different partitions, by design for strict row-wise random splitting.

**Note on licensing:** `cmn.txt` contains per-row CC-BY attribution. The script does not copy attribution into the model data, but retains source-line indices linking back to the original archive. Preserve the original attribution if redistributing the corpus or derived data and comply with applicable license terms.
