<p align="center">
  <img src="assets/plantvision-logo.svg" alt="PlantVision AI logo" width="170" />
</p>

# 🌿 PlantVision AI — Plant Disease Prediction

**Deep learning • Computer vision • Explainable AI • Retrieval-augmented generation • Streamlit**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15.1-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-2.15.0-D00000?logo=keras&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)
![Project](https://img.shields.io/badge/Project-Academic%20Group-238636)

## Overview

PlantVision AI is an academic group project for image-based plant disease recognition. It brings together a convolutional neural network (CNN), image-quality screening, prediction-confidence assessment, Grad-CAM visual explanations and a retrieval-assisted plant-health guidance interface in a Streamlit application.

The project explores more than classification accuracy: it also investigates model generalization to external datasets, uncertainty handling, and the quality of AI-generated guidance. It is a research and educational prototype, not a validated agricultural diagnostic service.

## Key features

| Feature | Description |
|---|---|
| Plant disease classification | A Keras model predicts among 38 plant and disease categories, including healthy classes. |
| Image quality checks | Screens input images before inference and surfaces quality concerns. |
| Prediction safety | Assesses confidence and ambiguous predictions rather than treating every output as reliable. |
| Explainable AI | Grad-CAM heatmaps help visualize image regions associated with a predicted class. |
| AI plant-health assistant | Optional Gemini or OpenAI-powered guidance, supported by retrieval and report/claim validation modules. |
| Analytics and history | Streamlit pages for exploring prediction records, real-world tests and feedback. |
| Model evaluation | Scripts for internal/external comparisons, class mapping and controlled domain adaptation. |
| Disease library | Reference information for exploring plant health and disease categories. |

## System architecture

```mermaid
flowchart TD
    A[Leaf image upload] --> B[Image quality assessment]
    B --> C[Image preprocessing]
    C --> D[TensorFlow / Keras classifier]
    D --> E[Prediction confidence and safety assessment]
    E --> F[Prediction result and review status]
    D --> G[Grad-CAM explanation]
    F --> H[Optional AI guidance]
    K[Retrieved knowledge] --> H
    H --> L[Report and claim validation]
    F --> M[History and analytics]
    G --> N[Streamlit interface]
    L --> N
    M --> N
```

*Conceptual application workflow; not a claim that each component is externally validated.*

## Technology stack

| Area | Tools |
|---|---|
| Programming | Python 3.11 |
| Deep learning | TensorFlow 2.15.1, Keras 2.15.0 |
| Data analysis | NumPy, pandas, scikit-learn |
| Image processing & visualization | Pillow, Matplotlib, Grad-CAM |
| Frontend and application | Streamlit |
| Generative AI | Optional Gemini / OpenAI integration, retrieval and validation modules |
| Model development | Jupyter notebooks, training and evaluation scripts |

## Model design and evaluation

The original training notebook documents a custom sequential CNN with RGB inputs of **128 × 128 × 3**, convolution blocks of 32, 64, 128, 256 and 512 filters, pooling, dropout, and a 38-unit softmax output. The saved summary lists **7,842,762 parameters**. These details describe the notebook architecture; the exact correspondence with the uploaded serialized checkpoint has not been independently established.

The repository's [external generalization notes](EXTERNAL_GENERALIZATION_FIX.md) report the following baseline diagnostics:

| Model / evaluation | Reported result |
|---|---:|
| Improved model — internal validation accuracy | 96.86% |
| Improved model — independent external diagnostic | ~9.22% |
| Production model — external diagnostic | ~7.20% |

These are documented historical results, not new measurements, and the high internal validation result must not be presented as real-world accuracy. The external performance gap motivates a controlled domain-adaptation experiment using separate 70% training, 15% validation and 15% untouched external test partitions. The improved/adapted checkpoints and external datasets are not included in this repository snapshot.

See [model provenance](reports/model_provenance.md) for verified and unverified training details, and [external generalization](EXTERNAL_GENERALIZATION_FIX.md) for the experimental procedure. Grad-CAM visualizations and confidence scores do not establish prediction correctness.

## Repository structure

```text
PlantVision-Plant-Disease-Prediction/
├── main.py                              # Streamlit application
├── trained_plant_disease_model.keras     # Uploaded model checkpoint
├── requirements.txt                     # Application dependencies
├── Train_plant_disease.ipynb              # Original training notebook
├── Test_plant_disease.ipynb               # Testing notebook
├── train_improved_model.py               # Candidate fine-tuning
├── image_quality.py                      # Input quality checks
├── prediction_safety.py                  # Prediction assessment
├── rag_knowledge.py                      # Knowledge retrieval
├── rag_embeddings.py                     # Retrieval support
├── rag_evaluation.py                     # Report validation
├── rag_claim_audit.py                    # Claim audit
├── evaluate_external_dataset.py          # External diagnostics
├── adapt_external_model.py               # Domain adaptation experiment
├── compare_external_models.py            # External model comparison
├── validate_gradcam.py                   # Explanation validation
├── assets/                              # Branding assets
├── reports/                             # Model provenance
├── scripts/                             # Checkpoint inspection
├── DEPLOYMENT.md                         # Original deployment notes
└── EXTERNAL_GENERALIZATION_FIX.md        # Generalization experiment notes
```

## Run locally

**Recommended environment:** Python 3.11. Open a terminal in a location where you want to keep the project.

```bash
git clone https://github.com/yashgavali28/PlantVision-Plant-Disease-Prediction.git
cd PlantVision-Plant-Disease-Prediction
```

Create and activate a virtual environment (Windows CMD):

```cmd
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Launch the app:

```bash
python -m streamlit run main.py
```

Open `http://localhost:8501` in a browser. Upload a suitable plant-leaf image and review the result, confidence and available explanations. The default model is included. If loading the older checkpoint fails, consult `convert_model_to_h5.py`, the model provenance report and deployment notes before changing dependency versions or model files.

### Optional AI assistant

Classification does not require a Gemini API key. For optional AI guidance, configure a provider key locally in `.streamlit/secrets.toml` (or via the environment):

```toml
GEMINI_API_KEY = "your-own-key"
# OPENAI_API_KEY = "your-own-key"
```

Never commit API keys or the secrets file. Keep `.venv/`, `.streamlit/secrets.toml`, generated prediction history, user images and local data out of public commits.

### Tests and model inspection

The repository includes tests for image quality, prediction safety and RAG quality. To run the standard unittest discovery if the tests are compatible with it:

```bash
python -m unittest discover -v
```

For read-only inspection of the uploaded checkpoint:

```bash
python scripts/inspect_model.py --model trained_plant_disease_model.keras --output reports/model_checkpoint_inspection.json
```

Training and external evaluation require the relevant local datasets and, for certain experiments, additional model checkpoints. See the source scripts and linked experiment documentation before running them.

## Deployment

The project is designed for Streamlit Community Cloud. Create an app from this repository with:

| Setting | Value |
|---|---|
| Repository | `yashgavali28/PlantVision-Plant-Disease-Prediction` |
| Branch | `main` |
| Main file | `main.py` |
| Python | `3.11` |

Configure optional API keys in Streamlit Secrets and confirm the model loads and a test prediction succeeds before sharing a live link. No live deployment URL is asserted here. The original deployment guide refers to the team repository's subfolder; in this standalone copy, `main.py` is at the root. Local history files on hosted instances may be ephemeral.

## Limitations and future work

- Improve generalization to independent field images and varied lighting/backgrounds.
- Validate performance by class on an untouched external dataset; assess confidence calibration and failure modes.
- Verify checkpoint architecture and training provenance independently.
- Evaluate retrieval and generated guidance for factual accuracy; avoid treating outputs as definitive agricultural advice.
- Improve reproducibility of datasets, checkpoints and experiment manifests.

## Contributors and attribution

This is a collaborative academic group project. This portfolio copy is maintained by **[Yash Gavali](https://github.com/yashgavali28)** with permission from a teammate. The original team repository is [atharavakadam21-crypto/fyp — Plant_Disease_Prediction](https://github.com/atharavakadam21-crypto/fyp/tree/main/Plant_Disease_Prediction).

Credit belongs to the original contributors and the project team. This repository is not a claim of sole authorship. Team members, individual responsibilities and any original upstream or dataset attribution should be documented according to the group's records. No new license is asserted; respect any applicable original code, model and dataset licenses.
