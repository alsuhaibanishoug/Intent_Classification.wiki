This wiki page documents the dataset preparation stage. The goal of this phase was to clean, translate, and expand the raw data into a balanced, high-quality dataset ready to train an intent classifier.
# 📋 Stage Overview: The Data Preparation Lifecycle
The data preparation followed a 6-step pipeline to ensure the text matched our target intents, lacked class bias, and contained enough volume for deep learning:
```text
[1. Translation] ──> [2. Alignment & Relabeling] ──> [3. Zero-Shot Synthesis]
                                                               │
[6. Augmentation Analysis] <── [5. Contextual MLM Loop] <── [4. Distribution Audit]
```
## 1. Multilingual Translation Phase
* Baseline Asset: The original raw dataset provided by the client was written entirely in Chinese.
* Action: We translated all raw user queries, support notes, and text fields into English.
* Reasoning: Doing the translation at the very beginning allowed us to use standard, high-performance base models (like distilbert-base-uncased) and open-source English NLP processing libraries.

## 2. Structural Audit & Relabeling
After translation, we evaluated the text against the specific categories outlined in the client's project brief.
* **The Conflict:** The client's initial spreadsheet used operational business groupings (e.g., "Service Guarantee", "Cashback for Positive Review", and "Shipping Courier"). However, the engineering brief required distinct classifier labels like `payment`, `logistics`, and `refund`.
* **Action:** We mapped and relabeled the original data. General delivery queries became `logistics`, invoicing and coupon questions became `payment`, and cancellation requests became `refund`. Queries that did not fit a specific operational box were moved to a standard `general_question` target class.

## 3. Zero-Shot Missing Category Generation
* **The Gap:** The client's brief required the model to handle several critical support and safety paths. However, the client's original dataset had zero sample rows for the following four categories: `complaint`, `self_harm_or_suicide_risk`, `technical_support`, and `unknown` (the out-of-scope handler).
* **Action:** We used a Large Language Model (LLM) to generate baseline text prompts for these missing categories. This step gave us our first raw text examples for these four intents, styled to match the conversational tone of the original client data.

## 4. Distribution Audit & Second-Pass Balancing
We combined our translated rows with the newly generated examples for the missing classes into a single file named [`combined_dataset.csv`](intent_classification_datasets/combined_dataset.csv). We then performed a thorough audit of this combined file.
* **The Bottleneck:** The initial dataset was heavily unbalanced. Some categories had a strong baseline of rows, while others had very few samples. This imbalance would cause a deep learning model to develop a bias toward the overrepresented classes.
* **The Correction:** To create a solid, even foundation before running the heavy data augmentation, we executed a second targeted LLM generation pass. We added highly varied, descriptive phrases until we reached exactly 25 unique examples per category across all 9 classes (yielding a perfectly uniform 225-row starting baseline file named [`data_new.csv`](intent_classification_datasets/data_new.csv)).

## 5. Contextual Masked Language Modeling (MLM) Augmentation
To expand our 225-row baseline into a robust corpus large enough for training/fine-tuning an intent classification model, we wrote an automated data augmentation script using distilbert-base-uncased.

### How the Augmentation Loop Works:
**1. Dynamic Target Scaling:** The script looks at each intent class individually. It loops through the text and generates variations until a class reaches a ceiling target of 1,000 rows.\
**2. Intent Anchor Word Protection (`INTENT_ANCHOR_WORDS`):** To stop the model from changing the core meaning of a phrase, we locked down critical business keywords (like "refund", "arrive", "suicide", "password", etc.). The script was banned from masking or replacing these words. For example, it could alter "when does the order arrive?" to "when does the package arrive?", but it could never replace the word "arrive".\
**3. Random Word Masking:** For standard words, the script inserts a `[MASK]` token and asks the model to predict the top 5 most contextually fitting synonyms.\
**4. De-duplication Check:** Every new sentence is normalized to lowercase and stripped of extra spaces. The code checks a running list and drops any exact duplicates to keep the data clean.

## 6. Augmentation Metrics and Analysis
The final execution log of our MLM data augmentation engine generated the following row distribution results:

```text
Final verified distribution counts per intent class:
label
complaint                    1000
technical_support            1000
self_harm_or_suicide_risk    1000
general_question              980
refund                        918
product_inquiry               886
payment                       763
unknown                       704
logistics                     685 

🚀 Balanced Expansion Complete!
Saved to: 'data_new_augmented_dataset.csv'
Use code with caution.
```
see [`data_new_augmented_dataset.csv`](intent_classification_datasets/data_new_augmented_dataset.csv).

### Analysis of the Final Dataset:
* **Massive Imbalance Correction:** The script successfully elevated our high-priority support, safety, and system intents (`complaint`, `technical_support`, `self_harm_or_suicide_risk`) to a perfect 1,000 rows.
* **Natural Stopping Thresholds:** The remaining categories (`payment`, `logistics`, etc.) leveled out between 685 and 980 rows. This happened because the script hit its safety execution limit (MAX_ATTEMPTS) and stopped generating rather than forcing lower-quality duplicate sentences into the data.
* **Semantic Diversity:** The final dataset ([`data_new_augmented_dataset.csv`](intent_classification_datasets/data_new_augmented_dataset.csv)) contains broad variations in sentence length, alternative vocabulary, and natural grammar changes. This forces the to be developed intent classification model to learn the true context of a user's request instead of just memorizing single keywords.
* **Splitting Readiness:** The clean distribution ensures that when we run a 70/15/15 split (Train, Validation, Test), every partition will have strong, balanced class representation with zero risk of data leakage.
---
**🎬 And that is a *raw-string* wrap on this stage!** \
The text is clean, the data is balanced, and the tensors are locked and loaded. See you in the next wiki entry about System Architecture and AI Workflow 🚀


