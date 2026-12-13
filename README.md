# Multimodal CTR Prediction Challenge (MM-CTR)

A lightweight MLP solution for **Task 2: Multimodal CTR Prediction** from the MM-CTR Challenge at the **WWW 2025 EReL@MIR workshop**.

---

[![Watch the video](https://img.youtube.com/vi/CttIiV1rxDc/maxresdefault.jpg)](https://www.youtube.com/watch?v=CttIiV1rxDc)

> 🎥 **Video walkthrough:** [Watch on YouTube](https://youtu.be/CttIiV1rxDc)

---

## 1. Overview

Multimodal recommendation is one of the most active topics in the research community. The challenge is split into two sub-tasks to meet the low-latency needs of industrial online inference:

| Task | Focus |
|------|-------|
| **Task 1** | Multimodal Item Embedding |
| **Task 2** | Multimodal CTR Prediction |
| **Task 1 & 2** | Cascaded optimization of both |

**Goal of this repository:** predict the probability that a user clicks an item (pCTR) using user history, item tags and the provided 128-d multimodal item embeddings. The metric is **AUC**.

<img src="./images/task1.jpg">

---

## 2. Task 1 – Multimodal Item Embedding

Learn item representations that help recommendation.

- **Input:** user historical interactions, item multimodal data (attributes, title, cover image).
- **Output:** item embeddings of size **128**.
- **Evaluation:** a fixed CTR model is provided. Replace its embedding features with yours, retrain, measure AUC on validation, and predict pCTR on test.
- **Constraints:**
  - No data outside the provided dataset.
  - Only open-source large models for embedding extraction.
  - The embedding model must **not** be trained end-to-end with the CTR model.

> In this repository Task 1 is **already done**: we use the embeddings provided by the organizers (`item_emb_d128`).


<img src="./images/task2.jpg">

---

## 3. Task 2 – Multimodal CTR Prediction

Design a CTR model that makes good use of the multimodal embeddings.

- **Input:** user click data + all items' multimodal embeddings.
- **Output:** predicted pCTR for the test set.
- **Evaluation:** train your own CTR model, check AUC on validation, submit pCTR on test.
- **Constraints:**
  - No pretrained large models directly for CTR prediction.
  - The model must be trained **end-to-end** on the given features and split.
  - Only **a single neural network** is allowed (no ensembles, no tree models).

**This repository solves Task 2 only** with a small MLP.

---

## 4. Dataset

| File | Rows | Description |
|------|------|-------------|
| `train.parquet` | 1,048,576 (first row group) | Training clicks |
| `valid.parquet` | 340,220 | Validation clicks |
| `test_unlabeled.parquet` | 343,025 | Test set (no labels) |
| `item_info.parquet` | – | Item tags + 128-d embedding |

Main columns:

- `label` – clicked (1) or not (0). Class balance is about 80% / 20%.
- `timestamp` – when the item was shown to the user.
- `hist_seq` / `hist_seq_ts` – last watched items and their timestamps.
- `item_tags` – tags of the video.
- `likes_level`, `views_level` – popularity levels.
- `item_emb_d128` – multimodal embedding of the item.

---

## 5. Pipeline

1. **Load** the parquet files with PyArrow / pandas.
2. **Merge** `item_info` into train, validation and test on `item_id`.
3. **Feature engineering**
   - `timestamp` → `hour`, `day`, `month`
   - `hist_seq_ts` → mean of non-zero values (then `log1p`)
   - `item_emb_d128` → flattened into 128 columns
   - Numeric features → `StandardScaler` (fitted on train only)
4. **Model** – MLP on 134 inputs (6 numeric + 128 embedding):

   ```
   Linear(134,128) → BatchNorm → ReLU → Dropout(0.4)
   → Linear(128,64) → ReLU → Dropout(0.3) → Linear(64,1)
   ```
5. **Training** – `BCEWithLogitsLoss`, AdamW (lr 3e-4, weight decay 1e-3), `ReduceLROnPlateau` on validation AUC, early stopping, best weights saved to `best_model.pth`.
6. **Prediction** – load best model, predict test set, save `predictioin.csv` and zip it for submission.

---

## 6. Evaluation

The metric is **AUC (Area Under the ROC Curve)**, computed on the validation set after every epoch.

- Epochs run: 80
- **Peak validation AUC: 0.6826 (epoch 77)**
- The learning rate was halved automatically each time the AUC stopped improving.

<img src="./images/evaluation.png">


---

## 7. Run

```bash
pip install torch pandas numpy scikit-learn pyarrow
```

1. Put the dataset in `./dataset/` (or mount Google Drive in Colab).
2. Set the paths at the top of the notebook:
   ```python
   TRANING_PATH = "./dataset/train.parquet"
   TEST_PATH    = "./dataset/test_unlabeled.parquet"
   INFO_PATH    = "./dataset/item_info.parquet"
   VAL_PATH     = "./dataset/valid.parquet"
   ```
3. Run all cells. The submission is written as a CSV with columns `ID, Task1&2`.

---

## 8. Challenge Info

- **Timeline:** submissions from Jan 26, 2025 – final end Mar 15, 2025.
- **Prizes:** 1st 1500 USD, 2nd 1000 USD, 3rd 500 USD, plus Task 1 / Task 2 winners and a travel award.
- **License:** winning code must be open-sourced under **MIT** or **Apache 2.0**.
- Portal (research use): https://www.codabench.org/competitions/5372/

---

## 9. Possible Improvements

- Add embedding layers for `user_id`, `item_id`, `hist_seq` and `item_tags` (planned in the feature notes, not used yet).
- Use all row groups of `train.parquet` instead of only the first.
- Try attention over `hist_seq` (still a single neural network).
