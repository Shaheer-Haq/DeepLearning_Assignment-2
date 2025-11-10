# Deep Learning — Assignment 2

Author: Shaheer Haq (21i-1657)

This repository contains the notebook and artifacts for Assignment 2 (Deep Learning). The project trains and evaluates two Siamese-style models for clause similarity/duplicate detection using a pairwise dataset derived from CSV files of legal clauses:

- A Siamese BiLSTM encoder (BiLSTM + max-pool)
- A Siamese CNN + Additive Attention encoder (CNN+Attn)

Both models are trained on pair data constructed from the provided CSVs and evaluated on a held-out test split. The project saves model checkpoints and evaluation artifacts in the `artifacts/` folder.

## Repository structure

- `i211657_Assignment2.ipynb` — Main notebook with the full pipeline (data ingestion, cleaning, pair construction, tokenization, models, training, evaluation, and saving artifacts).
- `best_BiLSTM.pt`, `best_CNNAttn.pt` — (if present) best checkpoints saved by training (top-level copies).
- `artifacts/` — generated outputs (models, reports, csvs):
  - `siamese_bilstm.pt` — final BiLSTM model state dict
  - `siamese_cnn_attention.pt` — final CNN+Attn model state dict
  - `vocab.json` — vocabulary mapping (stoi/itos) used by the models
  - `comparison.csv` — tabular comparison of final metrics for each model
  - `bilstm_report.txt`, `cnnatt_report.txt` — classification report text files

## Notebook summary (what each section does)

- Setup: imports, device, and configuration dataclass (`Config`).
- Data ingestion: `load_all_csvs_from_dir` and `load_legal_clause_dataset` — attempts to read CSVs from a provided directory (or KaggleHub fallback if available).
- Cleaning/pair construction: `make_pairs_fast` builds positive and negative pairs at scale.
- Tokenizer & vocab: whitespace tokenizer, `build_vocab_from_texts`, and caching of encoded ids.
- Models: `BiLSTMEncoder`, `CNNAttnEncoder`, and `SiameseClassifier` wrapper.
- Training: training loop with mixed precision and gradient accumulation. Early stopping and checkpoint saving (`best_<tag>.pt`).
- Evaluation: ROC + PR curves, metrics, sample qualitative examples, and artifact saving.

## Requirements

- Python 3.8+ (tested on 3.8–3.11)
- PyTorch (1.13+ / 2.x recommended) with CUDA if you want GPU training
- numpy, pandas, scikit-learn, matplotlib

Suggested minimal `requirements.txt` (create this file in your environment before installing):

```
torch
numpy
pandas
scikit-learn
matplotlib

# Optional (if you use GPU builds) - choose appropriate torch package for your CUDA:
# torch==2.0.1+cu118 - see https://pytorch.org for the correct spec
```

Install in PowerShell (example):

```powershell
# create & activate venv (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# install dependencies
pip install -r requirements.txt
```

If you prefer a single pip line (no requirements file):

```powershell
pip install torch numpy pandas scikit-learn matplotlib
```

Note: On Windows, the notebook sets DataLoader workers to 0 for compatibility. If you run on Linux, you may increase `CFG.num_workers` for speed.

## Dataset and running the notebook

The notebook expects a folder of CSV files where each CSV contains a text column and a label column. The ingestion code attempts to detect common column names (text-like: `text`, `clause_text`, `clause`, `content`, `sentence`; label-like: `type`, `label`, `clause_type`, `class`).

To run locally:

1. Place all dataset CSV files into a single folder (e.g., `data/clauses_csvs/`).
2. Open `i211657_Assignment2.ipynb` in Jupyter or VS Code and update the call to `load_legal_clause_dataset(preferred_dir=...)` to point to your local folder. Example (cell near data ingestion):

```python
# change this line in the notebook to point to your csv folder
df_raw = load_legal_clause_dataset(preferred_dir=r"C:\path\to\your\csv_folder")
```

3. Run all cells (restart kernel → run all). The notebook builds pairs, trains both models, evaluates them, and writes artifacts into `artifacts/`.

Notes:
- Tokenization is simple whitespace splitting (use `tokenize()` in the notebook to modify behavior).
- Vocabulary is built from the training split only (`CFG.max_vocab` controls size).
- Sequence length (`CFG.seq_len`), batch size (`CFG.batch_size`), and other hyperparameters are in `Config` at the top of the notebook.

## Reproducing training & evaluation (quick)

1. Ensure your environment has the dependencies and the dataset folder is accessible.
2. Open and run the notebook cells in order. Key cells to run if you want to skip exploration:
   - Data ingestion & pair construction cells
   - Tokenizer / cache building cells
   - Model definitions
   - Training cells (Module 5)
   - Test evaluation & artifact saving

### Loading saved models for inference

If you want to load a saved checkpoint and run inference elsewhere (or a smaller script), use something like the snippet below (adapt sizes and `stoi` accordingly):

```python
import json, torch
from pathlib import Path

# load vocab
vocab = json.load(open('artifacts/vocab.json','r',encoding='utf-8'))
stoi = vocab['stoi']
pad_idx = stoi['<pad>']

# re-create model architecture (same hyperparams as notebook)
# Example for BiLSTM encoder + siamese wrapper (pseudo):
# enc = BiLSTMEncoder(vocab_size=len(stoi), emb_dim=128, lstm_units=128, pad_idx=pad_idx)
# model = SiameseClassifier(enc, feat_dim=128*2)
# model.load_state_dict(torch.load('artifacts/siamese_bilstm.pt', map_location='cpu'))
# model.eval()

# then encode pairs and call model(a_ids, b_ids) -> logits
```

## Artifacts produced

- `artifacts/siamese_bilstm.pt` — BiLSTM model weights
- `artifacts/siamese_cnn_attention.pt` — CNN+Attn model weights
- `artifacts/vocab.json` — maps used to convert tokens to ids
- `artifacts/comparison.csv` — metrics summary for both models
- `artifacts/bilstm_report.txt`, `artifacts/cnnatt_report.txt` — sklearn classification reports

These are already provided in the workspace and are suitable for submission alongside the notebook.

## Results & evaluation

The notebook evaluates both models on a held-out test set and reports the following metrics:
- accuracy, precision, recall, F1
- ROC AUC and PR AUC

ROC and Precision-Recall curves are plotted during evaluation. The `comparison.csv` contains the main metrics summarized per model so you can quickly compare.

## Assumptions & limitations

- Tokenization is simple whitespace splitting. Results may improve with a better tokenizer (e.g., WordPiece, SentencePiece, or a language-specific tokenizer).
- Dataset CSVs must contain identifiable `text` and `label` columns (see the common column name heuristics in the ingestion code). If your CSVs use other column names, either rename the columns or modify `load_all_csvs_from_dir` accordingly.
- The dataset builder `make_pairs_fast` requires at least two examples per label to create positive pairs; labels with singletons are ignored.
- The models use max-pooling for BiLSTM and additive attention for CNN; further improvements could include transformer encoders or fine-tuned pre-trained embeddings.


## License

This repository contains course work. If you plan to publish to GitHub publicly, consider adding a license (for example, MIT). If unsure, consult your instructor or university policy about publishing assignments.
