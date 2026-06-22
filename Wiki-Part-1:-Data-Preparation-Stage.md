This wiki page documents the dataset preparation stage. The goal of this phase was to clean, translate, and expand the raw data into a balanced, high-quality dataset ready to train an intent classifier.

# 📋 Stage Overview: The Data Preparation Lifecycle

The data preparation followed a 6-step pipeline to ensure the text matched our target intents, lacked class bias, and contained enough volume for deep learning:

```text
[1. Translation] ──> [2. Alignment & Relabeling] ──> [3. Zero-Shot Synthesis]
                                                               │
[6. Training data Augmentation] <── [5. Second-Pass Balancing] <── [4. Distribution Audit]
```
## 1. Multilingual Translation Phase

* **Baseline Asset:** The original raw dataset provided by the client was written entirely in Chinese.
* **Action:** We translated all raw user queries, support notes, and text fields into English.
* **Reasoning:** Doing the translation at the very beginning allowed us to use standard, high-performance base models (like `distilbert-base-uncased`) and open-source English NLP processing libraries.

## 2. Structural Audit & Relabeling

After translation, we evaluated the text against the specific categories outlined in the client's project brief.
* **The Conflict:** The client's initial spreadsheet used operational business groupings (e.g., "Service Guarantee", "Cashback for Positive Review", and "Shipping Courier"). However, the engineering brief required distinct classifier labels like `payment`, `logistics`, and `refund`.
* **Action:** We mapped and relabeled the original data. General delivery queries became `logistics`, invoicing and coupon questions became `payment`, and cancellation requests became `refund`. Queries that did not fit a specific operational box were moved to a standard `general_question` target class.

## 3. Zero-Shot Missing Category Generation

* **The Gap:** The client's brief required the model to handle several critical support and safety paths. However, the client's original dataset had zero sample rows for the following four categories: `complaint`, `self_harm_or_suicide_risk`, `technical_support`, and `unknown` (the out-of-scope handler).
* **Action:** We used a Large Language Model (LLM) to generate baseline text prompts for these missing categories. This step gave us our first raw text examples for these four intents, styled to match the conversational tone of the original client data.

## 4. Distribution Audit

After combining the translated rows with the newly generated examples for the missing categories, we reviewed the overall dataset distribution across all nine intent classes.
* **The Finding:**
 The dataset was heavily unbalanced. Some categories had a strong baseline of examples, while others had very few samples.
* **Risk:**
 Training directly on this distribution could cause the model to favor overrepresented categories and perform poorly on low-volume classes.
* **Outcome:** The audit identified which labels required additional examples before creating the final dataset version.

## 5. Second-Pass Balancing

Based on the distribution audit, a second targeted LLM generation pass was used to improve coverage across all nine intent classes.
* **Initial Balancing:** 
The first balanced baseline contained approximately 25 examples per category, resulting in a 225-row dataset.

* **Additional Refinement:** 
More examples were added to strengthen categories and intent boundaries that showed confusion during testing.

**Intent Boundary Improvements**\
Additional examples were added to improve separation between:
* `refund` vs `payment`
* `refund` vs `logistics`
* `refund` vs `general_question`
* `technical_support` vs `logistics`

**Crisis Support and Contrast Improvements**\
Additional examples were added for safety-related phrases such as:

``` text
crisis line
national crisis line
suicide hotline
crisis helpline
mental health emergency hotline
suicide prevention
urgent mental health support
```
Contrast examples were also added to distinguish similar contact requests:
``` text
Please give me the phone number for the national crisis line
→ self_harm_or_suicide_risk

Can I have the courier phone number?
→ logistics

What is your customer service phone number?
→ general_question
```
The final cleaned and balanced dataset contains 588 examples across the nine intent categories.
```text
Final verified distribution counts per intent class:

complaint                    60
general_question             69
logistics                    70
payment                      60
product_inquiry              60
refund                       60
self_harm_or_suicide_risk    89
technical_support            60
unknown                      60
```

## 6. Contextual Masked Language Modeling (MLM) Augmentation on Training split
After cleaning and balancing the full dataset, it was divided into a stratified training, validation, and test split with `70%/15%/15%` receptively.\
To expand our training split baseline into a robust corpus large enough for training/fine-tuning an intent classification model, we wrote an automated data augmentation script using distilbert-base-uncased.\
The validation and test splits were not augmented. This prevents data leakage and ensures evaluation is performed using unchanged, unseen examples.

### How the Augmentation Loop Works:

**1. Dynamic Target Scaling:** 

The script looks at each intent class individually. It loops through the text and generates variations until the required category coverage is reached.

**2. Intent Anchor Word Protection (`INTENT_ANCHOR_WORDS`):** 

To stop augmentation from changing the core meaning of a phrase, critical business keywords (like "refund", "arrive", "suicide", "password", etc.) and multi-word intent phrases were protected. The script was prevented from masking or replacing these words. For example, it could alter "when does the order arrive?" to "when does the package arrive?", but it could never replace the word "arrive".

**3. Random Word Masking:** 
For non-anchor words, the script inserts a `[MASK]` token and asks the model to predict contextually suitable alternatives.

**4. De-duplication Check:** 
Every generated sentence is normalized to lowercase and stripped of extra spaces. The code checks a running list and drops exact duplicates to keep the training data clean.

---

**🎬 And that is a *raw-string* wrap on this stage!** \
The text is clean, the data is balanced, and the tensors are locked and loaded. See you in the next wiki entry about System Architecture and AI Workflow 🚀


