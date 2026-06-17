Welcome to the Intent_Classification wiki!\
Here you can know more about Intent_Classification and as how to use it, and how we designed it!

See:
1. **[Wiki Part 1: Data Preparation Stage](https://github.com/alsuhaibanishoug/Intent_Classification/wiki/Wiki-Part-1:-Data-Preparation-Stage)**
2. **[Wiki Part 2: Model Architecture & Fine‐Tuning Pipeline Guide](https://github.com/alsuhaibanishoug/Intent_Classification/wiki/Wiki-Part-2:-Model-Architecture-&-Fine%E2%80%90Tuning-Pipeline-Guide)**
3. **[Wiki Part 3: Local Evaluation & Latency Benchmarks Guide](https://github.com/alsuhaibanishoug/Intent_Classification/wiki/Wiki-Part-3:-Local-Evaluation-&-Latency-Benchmarks-Guide)**
---
# 🗺️ Intent Classification Project Technical Documentation

Welcome to the central engineering wiki for the **Multi-Class Intent Classification Engine**. This documentation outlines our end-to-end development cycle, from raw client-data restructuring to optimizing deep learning pipelines for production deployment.

Our core objective was to architect a high-performance, low-latency, and cost-efficient system using **DistilBERT** (`distilbert-base-uncased`) to dynamically map unstructured customer storefront queries into **9 distinct operational intent classes**:

```text
 ├── complaint                   ├── product_inquiry
 ├── technical_support           ├── payment
 ├── self_harm_or_suicide_risk   ├── unknown
 ├── general_question            └── logistics
 └── refund
```

---

## 📈 Executive Performance Snapshot

*   **Production Architecture:** Finetuned Transformer (`distilbert-base-uncased`)
*   **Final Holdout Test Accuracy:** `1.0000` (100% precision and recall across all 9 target intents)
*   **Average CPU Latency:** `13.97 ms` on a standard consumer laptop CPU
*   **P95 Operational Line:** `15.97 ms` (95% of customer phrases process in under 16ms)
*   **Core Throughput:** ~71 live requests per second per CPU core

---

## 📖 Complete Project Roadmap (Table of Contents)

This technical wiki is broken down into three logical phases. Click on any section below to explore our engineering blueprints, experimental logs, and architectural validation metrics:

### 📑 [Wiki Part 1: Data Preparation Stage](https://github.com/alsuhaibanishoug/Intent_Classification/wiki/Wiki-Part-1:-Data-Preparation-Stage)
*   **Translation & Auditing:** Converting unstructured raw client strings from Chinese to English while stripping out format noise.
*   **Structural Relabeling:** Re-mapping customer communications into uniform engineering targets matching the product brief.
*   **Data Synthesis & Augmentation:** Running Zero-Shot category generation to handle empty classes, followed by Contextual Masked Language Modeling (MLM) to safely scale the training footprint.

### 🏗️ [Wiki Part 2: Model Architecture & Fine‐Tuning Pipeline Guide](https://github.com/alsuhaibanishoug/Intent_Classification/wiki/Wiki-Part-2:-Model-Architecture-&-Fine%E2%80%90Tuning-Pipeline-Guide)
*   **The Paradigm Selection:** Why we rejected classical machine learning baselines (Naive Bayes, Logistic Regression) after they collapsed during live out-of-distribution text inference testing.
*   **Transfer Learning Loop:** Configuring DistilBERT parameters with Weight Decay regularizers and early stopping circuit breakers to defend against text memorization.

### 📊 [Wiki Part 3: Local Evaluation & Latency Benchmarks Guide](https://github.com/alsuhaibanishoug/Intent_Classification/wiki/Wiki-Part-3:-Local-Evaluation-&-Latency-Benchmarks-Guide)
*   **Production Benchmarking:** Isolating CPU cache warm-up cycles to measure pure operational microsecond latency deltas.
*   **Quality Validation Matrix:** Full breakdown of the test dataset classification table showing perfect precision, recall, and F1 boundaries.
*   **Deployment Guidelines:** Configuration map for running the live interactive CLI terminal tool (`predict.py`) and performance scripts.

---

## 📂 Quick-Access Repository Directory

If you want to view the source code directly from the main code branch, explore these file groupings:
*   📁 **[`intent_classification_datasets/`](https://github.com)**: Tracks the full file-by-file dataset evolution from the original raw audit up to the final MLM augmented matrix.
*   📁 **[`notebooks/`](https://github.com)**: Contains our separate notebooks for automated data augmentation, data health analysis, and the PyTorch fine-tuning loop.
*   📄 **[`predict.py`](https://github.com)**: The live, interactive CLI inference environment.
