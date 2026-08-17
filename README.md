# Noun-Chunk Tagging with a Recurrent Neural Network (RNN)

This project is an implementation of a **Recurrent Neural Network (RNN)**, trained with **Backpropagation Through Time (BPTT)** and the **Adam optimizer**. It reads a POS-tagged sentence one token at a time and predicts, for every token, whether it starts a new noun chunk (`1`) or continues the previous one (`0`). It uses `train.jsonl` for training the model and unseen `test.jsonl` for model evaluation.
## Problem

Given a sentence with a POS tag per token, mark the **noun chunks** in the sentence.

A noun chunk is a short phrase built around a noun, optionally preceded by a
determiner and/or an adjective, e.g. `[the big field]`, `[brown balls]`, `[Boys]`.
- The **noun is compulsory**.
- Determiners (`DT`) and adjectives (`JJ`) are **optional** and, when present,
  precede the noun.

### Labels

**POS tags** (only 4 are used):

| Tag | Meaning     | ID |
|-----|-------------|----|
| NN  | Noun        | 1  |
| DT  | Determiner  | 2  |
| JJ  | Adjective   | 3  |
| OT  | Other       | 4  |

**Chunk tags** (what the model must predict):
- `1` — token starts a new chunk (this includes the first token of a noun chunk,
  as well as *every* token that is not part of a chunk, e.g. verbs, punctuation).
- `0` — token continues the noun chunk started by the previous token(s)
  (i.e. a `DT`/`JJ` followed by more of the same chunk, ending in the `NN`).

**Example**

```
tokens:     Boys  play  joyfully  with  brown  balls  in   the  green  big  field
pos_tags:     1     4       4       4     3      1      4    2     3     3    1
chunk_tags:   1     1       1       1     1      0      1    1     0     0    0
```

`[the green big field]` is one chunk → `the`=1 (start), `green`=0, `big`=0, `field`=0.
`brown balls` is one chunk → `brown`=1 (start), `balls`=0.


## What the notebook does

1. Loads `train.jsonl` from Google Drive.
2. Implements the RNN, BPTT, and Adam optimizer.
3. Runs **5-fold cross-validation** over the training data and reports per-fold and average token-level accuracy.
4. Trains a **final model on the full training set**.
5. Accumulates gradients over mini-batches and applies dynamic Adam step updates for rapid convergence.
6. Shows misclassified sentences for error analysis.
7. At the very end, loads `test.jsonl` (place it in the same input folder) and reports test-set accuracy using the model trained on the full training data.

## Repo / Colab layout

```
Noun_Chunk_Tagging/
├── Noun_Chunk.ipynb
├── input/
│   ├── train.jsonl
│   └── test.jsonl      
└── README.md
```

On Colab, the notebook mounts Google Drive and expects the files under
`MyDrive/Noun_Chunk_Tagging/input/`. Update the single `INPUT_DIR` path variable
in the "Set paths" cell if you use a different location.

## Results

The model was evaluated on a held-out test set of **3,453 sentences**. The model successfully captures grammatical dependencies and significantly reduces False Positives, achieving a final **F1 Score of ~0.90**. 

**Test Set Performance:**

| Metric | Score |
| :--- | :--- |
| **F1 Score** | `0.9043` |
| **Precision** | `0.8544` |
| **Recall** | `0.9603` |
| **Token-Level Accuracy** | `0.8675` |
| **Sentence Exact-Match** | `0.2659` |