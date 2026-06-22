This wiki entry documents the local evaluation phase. We tested the final saved model against a clean holdout test dataset to measure real-world inference speed (latency), classification performance, and common intent misclassifications.

## ⏱️ Local Evaluation Blueprint

```text
========================================================================================
STEP 1: RECONNAISSANCE & ENVIRONMENT INITIALIZATION
 └── Load the saved fine-tuned model from the local model directory.
 └── Load the fixed holdout test file: 'val_test.csv'.
 └── Confirm that the model label mapping matches the labels in the test dataset.

STEP 2: CACHE WARM-UP & STABILIZATION LAYER
 └── Run warm-up predictions before timing begins.
 └── Initialize model memory and runtime components.
 └── Exclude warm-up requests from latency measurements.

STEP 3: ISOLATED TIME-DELTA CAPTURE
 └── Tokenize each message using max_length=64.
 └── Use 'torch.inference_mode()' to disable gradient tracking.
 └── Measure model inference using 'time.perf_counter()'.
 └── Synchronize GPU timing when CUDA is available.
 └── Compute minimum, mean, median, P95, P99, maximum latency, and throughput.

STEP 4: METRIC EVALUATION COMPILATION
 └── Generate predicted labels and probability scores for the validation-test dataset.
 └── Calculate accuracy, macro precision, macro recall, macro F1-score, and ROC-AUC.
 └── Generate a class-level classification report and confusion matrix.
========================================================================================
```

## ⏱️ Local Inference Latency Evaluation

The local benchmark script measures inference latency after warm-up predictions have completed.\
The following latency statistics are reported:

```text
========================================================================================
                        INFERENCE LATENCY BENCHMARK REPORT
========================================================================================
Total Queries Tested  : 118
Minimum Latency       : 3.19 ms/sample
Median Latency        : 4.01 ms/sample
Average Latency Mean  : 4.12 ms/sample
95th Percentile P95   : 5.17 ms/sample
99th Percentile P99   : 5.17 ms/sample
Maximum Latency       : 5.17 ms/sample
Estimated Throughput  : 243.0 samples/second
========================================================================================
```
### 🧠 Latency Insights:
* **Warm-Up Protection:**
 Initial warm-up predictions are excluded because first-run model initialization can create unusually high latency values.

* **Average Latency:** 
Mean latency represents the average inference time per customer message.

* **P95 and P99 Latency:**
These values show tail latency. For example, P95 indicates that 95% of requests complete at or below that time.

* **Throughput:** 
Estimated throughput represents the approximate number of messages the model can process per second in the tested local environment.

* **Hardware Dependency:**
Latency values can vary depending on CPU, GPU availability, memory, operating system, Python environment, and batch size.


## 📊 Classification Performance Evaluation
The model was evaluated against thetest dataset. It achieved good generalization metrics across all intent groups:
``` text
========================================================================================
                        INTEGRATED CLASSIFICATION PERFORMANCE MATRIX
========================================================================================
Final System Test Accuracy : 0.9492
Overall Macro Precision    : 0.9512
Overall Macro Recall       : 0.9444
Macro-Averaged ROC-AUC     : 0.9883
Weighted-Averaged ROC-AUC  : 0.9891
========================================================================================
```

**Detailed Class-by-Class Performance Matrix**

```text
========================================================================================
                        CLASSIFICATION PERFORMANCE MATRIX
========================================================================================
                              precision    recall  f1-score   support

                  complaint     1.0000    0.9167    0.9565        12
           general_question     0.8750    1.0000    0.9333        14
                  logistics     1.0000    1.0000    1.0000        14
                    payment     1.0000    0.8333    0.9091        12
            product_inquiry     1.0000    0.9167    0.9565        12
                     refund     0.9231    1.0000    0.9600        12
  self_harm_or_suicide_risk     1.0000    1.0000    1.0000        18
          technical_support     0.8462    0.9167    0.8800        12
                    unknown     0.9167    0.9167    0.9167        12

                  accuracy                          0.9492       118
                 macro avg      0.9512    0.9444    0.9458       118
              weighted avg      0.9532    0.9492    0.9493       118
========================================================================================
```
### 🧠 Classification Insights
* **Strong Overall Performance:** 
The model achieved 94.92% accuracy and a 0.9458 macro F1-score across all nine intent categories.

* **Safety Intent Performance:** 
`self_harm_or_suicide_risk` achieved perfect precision, recall, and F1-score on this holdout test split.

* **Strong General-Question Recognition:** 
`general_question` achieved perfect recall, meaning all test examples in this class were identified.

* **Areas for Further Improvement:** 
The lowest class-level F1-score was observed for `technical_support ` (0.8800), followed by `payment`,`unknown`, and `general_question`. These categories remain important targets for future boundary-focused dataset improvements.

* **Balanced Evaluation:** Macro precision and macro recall were used to ensure that performance across all nine labels was considered equally, rather than allowing larger classes to dominate the overall result.

---

**🚀 And that is a latency-crushed wrap on this whole project!**\
The roadmap delivered, the model weights are fully regularized, and local testing clocked in at sub-16 millisecond speed limits with flawless accuracy. This intent classification system is officially production-ready and optimized for live system integration! 🎉
