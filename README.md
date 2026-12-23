# ACOS Explicit vs. Implicit Aspect-Target Classifier — Interactive Prototype

Interactive **Streamlit** research prototype accompanying the IEEE paper:

> **Explicit and Implicit Aspect-Target Classification in Product Reviews: Feature Ablation, Cross-Domain Transfer, and Statistical Evaluation**
>
> *Nikhil Kumar Singh, Satwik Shaw, Ravikant Raj, Prateek Kumar, and Parth Rathore*
> Department of Computer Science Engineering (Artificial Intelligence), KIET Deemed to be University, Ghaziabad, India

---

## What's Included
- **Live Predictor:** Test any Laptop or Restaurant review sentence with 5 trained models (`D+LR`, `D+SGD`, `D+LinearSVC`, `B+LinearSVC`, `A+LinearSVC`), one-click demo presets, probability scores, **live contributing-feature chart**, 14 structural feature inspection, and side-by-side config comparison.
- **Batch CSV Test:** Upload any CSV (`sentence`, `category`) or use the built-in 15-row ACOS test sample and download predictions as CSV.
- **Paper Benchmarks:** Interactive tables + paper figures covering Laptop-ACOS, Restaurant-ACOS, frozen DistilBERT baseline, Stratified vs. Sentence-Grouped CV, exact McNemar tests, and cross-domain transfer.
- **Calibration & Errors Lab:** Interactive **decision threshold slider (τ)** with live Confusion Matrix, Macro F1, Implicit Recall/F1, category error rates with Wilson 95% CIs, and real sample errors.
- **Dataset Audit & About:** Exact split statistics, duplicate/conflict counts, and Bayes accuracy ceilings.

---

## 1. Run Locally in VS Code (Teacher Demo)

1. Open **VS Code** → **File → Open Folder...** → select `ACOS_Aspect_Classifier_Prototype`.
2. Open the integrated terminal (`Ctrl + ~`).
3. *(First time only)* Install dependencies if needed:
   ```bash
   pip install -r requirements.txt
   ```
4. Start the app:
   ```bash
   python -m streamlit run app.py
   ```
   *(Or simply double-click `run_app.bat`!)*
5. Your browser opens automatically at `http://localhost:8501`.

---

## 2. Deploy Live on Streamlit Community Cloud (Free Public URL)

1. Create a free GitHub repository (e.g., `acos-aspect-classifier`).
2. Push this folder to GitHub (via VS Code Source Control tab or terminal):
   ```bash
   git init
   git add .
   git commit -m "Initial commit: ACOS Aspect-Target Classifier prototype"
   git branch -M main
   git remote add origin https://github.com/<your-username>/acos-aspect-classifier.git
   git push -u origin main
   ```
3. Go to **[share.streamlit.io](https://share.streamlit.io)** and sign in with GitHub.
4. Click **Create app → Yup, I have an app**:
   - **Repository:** `<your-username>/acos-aspect-classifier`
   - **Branch:** `main`
   - **Main file path:** `app.py`
5. Click **Deploy!** — in ~1–2 minutes you'll get a live shareable `https://<app-name>.streamlit.app` link!

> Note: All models are pre-trained and serialized in `models/` (lightweight `.joblib` files — no GPU, PyTorch, or TensorFlow needed for deployment).

---

## Re-training Models (Optional)
```bash
python train_models.py
```

## Project Structure
```text
ACOS_Aspect_Classifier_Prototype/
├── app.py                   # Main Streamlit web application
├── features.py              # Shared cleaning & 14-feature extractor module
├── train_models.py          # Trains & saves serialized models
├── requirements.txt         # Lightweight deployment dependencies
├── run_app.bat              # 1-click Windows launcher for teacher demo
├── .streamlit/config.toml   # Clean academic steel-blue light theme
├── .vscode/                 # VS Code settings & Run task
├── models/                  # Pre-trained Laptop & Restaurant joblib models
├── data/                    # Official ACOS TSVs + sample batch CSVs
├── results/                 # Verified JSON experiment logs & prediction CSVs
└── figures/                 # Classic IEEE-style PNG charts
```
