This wiki entry documents the model selection, architectural engineering, training configurations, and the core end-to-end Machine Learning workflow designed to transition our dataset into a high-speed production intent classifier.

# 🏗️ Architectural Paradigm Selection: Why Transformers?

Before committing to deep learning optimization loops, we conducted an initial trade-off matrix evaluating three primary methodology paths against the explicit constraints defined in our project brief: **Minimal baseline text volume, low-latency execution constraints, and cost-efficient CPU production deployment.**

| Architecture Path | Pros | Cons | Decision Verdict |
| :--- | :--- | :--- | :--- |
| **Classical ML Baselines** *(TF-IDF + Multinomial Naive Bayes)* | • Ultra-lightweight<br>• Fast CPU inference<br>• Simple training pipeline | • More dependent on keyword overlap<br>• Can struggle with contextual phrasing<br>• Less robust to unseen wording | **NOT SELECTED** |
| **Deep Learning Models** *(Custom Bi-LSTM / CNN)* | • Better sequence tracking<br>• Flexible structure | • Larger data requirement<br>• Can overfit on small text datasets<br>• Higher training compute | **NOT SELECTED** |
| **Pre-trained Transformers** *(`distilbert-base-uncased`)* | • Strong contextual understanding<br>• Performs well on smaller datasets through transfer learning<br>• Better handling of semantically similar intents | • Larger model size<br>• More complex training and deployment pipeline | ** SELECTED ✅** |


#### The Strategic Trade-Off

When text training rows are limited, training network embeddings from scratch can lead to overfitting. The Transformer architecture allows us to leverage **Transfer Learning**. By initializing a model already pre-trained on large English corpora (`distilbert-base-uncased`), the network already understands general language mechanics. We only need to fine-tune the classification layers to recognize our specific 9 target storefront categories.

To meet the project performance requirements, we selected **DistilBERT**:

* **Latency Optimized:** DistilBERT is a smaller transformer model designed for faster inference than standard BERT.
* **Cost Efficient:** It has fewer parameters than standard BERT while retaining strong language-understanding performance.

---

# 🛠️ The End-to-End AI/ML Engineering Workflow
This visual overview maps our production training and local inference workflow pipeline from text file loading to live customer client response execution.


``` text
       [ Cleaned and Balanced Dataset ]
                      │
                      ▼
      [ Fixed Stratified Training/Val/Test Split ] (70 / 15 / 15 Layout)
                      │
                      ▼
 [ Training-Only MLM Augmentation on train.csv ]
                      │
                      ▼
      [ Integer Label Encoder Pipeline ] (e.g., "refund" ──> 5)
                      │
                      ▼
    [ DistilBERT Tokenization Layer ] (Truncation=128, Padding=True)
                      │
                      ▼
      [ PyTorch Numeric Tensor Batching ]
                      │
                      ▼
┌─────────────────────┴────────────────────────────────────────────────────────┐
│  GRADIENT FINE-TUNING LOOP                                                   │
│                                                                              │
│  [ Train on train.csv ]                                                      │
│  [ Validate on validation.csv after each epoch ]                             │
│  [ Monitor selected validation metric ]                                      │
│  [ Apply early stopping when validation performance does not improve ]       │
│  [ Reload the best checkpoint at the end of training ]                       │
└─────────────────────┬────────────────────────────────────────────────────────┘
                      │
                      ▼
          [ model.save_pretrained() ] ──> Saves model configuration and weights
                      │
                      ▼
         [ Holdout Test Evaluation using test.csv ]
                      │
                      ▼
         [ Local Deployment Workflow ]
                      │
                      ▼
   [ Post-Processing Softmax Layer ] ──> Generates Top 3 Sorted Intents
                      │
                      ▼
  [ Production JSON Output Payload ] ──> "requires_human_review": true / false

```

# 🎛️ Hyperparameter Regularization & Overfitting Protections

Because our expanded dataset contains contextually generated variations, an unregularized Transformer will quickly begin to memorize unique words rather than learning broad concepts. We configured specific training boundaries within the Hugging Face TrainingArguments to prevent this behavior.

#### 1. Weight Decay (`weight_decay=0.01`)

Weight decay is used as a regularization technique to reduce the risk of the model memorizing individual training phrases instead of learning broader intent patterns.

#### 2. Learning Rate Moderation (`learning_rate=3e-5`)

A conservative learning rate is used during fine-tuning to reduce the risk of catastrophic forgetting, where the model overwrites useful pre-trained language knowledge while adapting to the smaller intent-classification dataset.

#### 3. Early Stopping Callback (`early_stopping_patience=3`)

The `EarlyStoppingCallback` is used to monitor validation performance during training.
The training workflow includes:
``` text
eval_strategy="epoch"
save_strategy="epoch"
load_best_model_at_end=True
metric_for_best_model="macro_f1"
greater_is_better=True
```
The model is evaluated after each epoch, and the best checkpoint is selected using validation macro F1.
Early stopping ends training when the selected validation metric does not improve for the configured number of consecutive evaluation rounds.

#### 4. Evaluation Metrics
The final model evaluation includes:
* Accuracy
* Macro precision
* Macro recall
* Macro F1-score
* Macro ROC-AUC
* Weighted ROC-AUC
* Class-level precision, recall, and F1-score
* Confusion matrix
* Misclassified examples and misclassification pairs
* Local inference latency statistics
Macro metrics are especially important because they treat all nine intent categories equally, including lower-volume or safety-related categories.

---

**🚀 And that is a *loss-converged* wrap on this stage!**\
The hyperparameters held the line, the accuracy crushed it, and the weights are officially locked. See you in the next wiki entry where we benchmark this model’s local speed limits! ⏱️
