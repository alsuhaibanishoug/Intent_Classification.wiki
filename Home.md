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
## Intent Descriptions

| Intent | Description |
|---|---|
| `complaint` | Dissatisfaction, frustration, poor service, or unresolved issue. |
| `product_inquiry` | Product features, availability, compatibility, usage, or recommendation. |
| `technical_support` | Login, account access, password, website, app, or system issue. |
| `payment` | Billing, payment status, invoice, charge, discount, or transaction. |
| `self_harm_or_suicide_risk` | Self-harm, suicide, crisis support, overdose, poisoning, or urgent safety risk. |
| `unknown` | Insufficient or unclear information to identify an intent reliably. |
| `general_question` | General business, policy, contact, or service question. |
| `logistics` | Shipping, delivery, tracking, courier, address, or order-status request. |
| `refund` | Refund, return, cancellation, exchange, reimbursement, or return-label request. |

---

## 📈 Executive Performance Snapshot

*   **Production Architecture:** Fine-tuned Transformer (`distilbert-base-uncased`)
*   **Final Holdout Test Accuracy:** `0.9492` (92% precision and 91% recall across all 9 target intents)
*   **Average CPU Latency:** `4.12 ms` on a standard consumer laptop CPU
*   **P95 Operational Line:** `5.17 ms` (95% of customer phrases process in under 6ms)
*   **Core Throughput:** ~243 live requests per second per CPU core

---

## 📖 Complete Project Roadmap (Table of Contents)

This technical wiki is broken down into three logical phases. Click on any section below to explore our engineering blueprints, experimental logs, and architectural validation metrics:

### 📑 [Wiki Part 1: Data Preparation Stage](https://github.com/alsuhaibanishoug/Intent_Classification/wiki/Wiki-Part-1:-Data-Preparation-Stage)
*   **Translation & Auditing:** Converting unstructured raw client strings from Chinese to English while stripping out format noise.
*   **Structural Relabeling:** Re-mapping customer communications into uniform engineering targets matching the product brief.
*   **Data Synthesis & Augmentation:** Running Zero-Shot category generation to handle empty classes, followed by Contextual Masked Language Modeling (MLM) to safely scale the training footprint.

### 🏗️ [Wiki Part 2: Model Architecture & Fine‐Tuning Pipeline Guide](https://github.com/alsuhaibanishoug/Intent_Classification/wiki/Wiki-Part-2:-Model-Architecture-&-Fine%E2%80%90Tuning-Pipeline-Guide)
* **The Paradigm Selection:** We compared Classical ML, Deep Learning, and Transformer models, selecting DistilBERT for its balance of contextual understanding and efficient inference.
*   **Transfer Learning Loop:** Configuring DistilBERT parameters with Weight Decay regularizers and early stopping circuit breakers to defend against text memorization.

### 📊 [Wiki Part 3: Local Evaluation & Latency Benchmarks Guide](https://github.com/alsuhaibanishoug/Intent_Classification/wiki/Wiki-Part-3:-Local-Evaluation-&-Latency-Benchmarks-Guide)
*   **Production Benchmarking:** Isolating CPU cache warm-up cycles to measure pure operational microsecond latency deltas.
*   **Quality Validation Matrix:** Full breakdown of the test dataset classification table showing precision, recall, F1, and ROC-AUC boundaries.
*   **Deployment Guidelines:** Configuration map for running the live interactive CLI terminal tool (`predict.py`) and performance scripts.

---

## 📂 Quick-Access Repository Directory

If you want to view the source code directly from the main code branch, explore these file groupings:
*   📁 **[`notebooks/`](https://github.com/alsuhaibanishoug/Intent_Classification/tree/main/notebooks)**: Contains our notebook for the fine-tuning process.
*   📄 **[`predict.py`](https://github.com/alsuhaibanishoug/Intent_Classification/blob/main/predict.py)**: The live, interactive CLI inference environment.
*   📄 **[`evaluate_model.py`](https://github.com/alsuhaibanishoug/Intent_Classification/blob/main/evaluate_model.py)**: Where latency benchmarking & performance reporting scripts is.
* **[`ui_app.py`](https://github.com/alsuhaibanishoug/Intent_Classification/blob/main/ui_app.py)**: Where streamlit web interface is.