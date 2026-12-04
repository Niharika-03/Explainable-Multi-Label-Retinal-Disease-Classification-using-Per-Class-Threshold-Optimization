# Explainable Multi-Label Retinal Disease Classification Using Per-Class Threshold Optimization

An end-to-end deep learning and Explainable AI (XAI) pipeline for multi-label classification of **45 retinal conditions** using the **RFMiD** fundus image dataset, built to address severe class imbalance and provide visual clinical interpretability.

## Project Highlights
- **Multi-Label Classification:** Predicts 45 distinct retinal disease classes from fundus images.
- **Architecture Comparison:** Benchmarks CNN and Vision Transformer backbones for multi-label retinal screening.
- **Class Imbalance Handling:** Applies disease-specific **per-class threshold optimization** to improve precision-recall balance on rare conditions.
- **Explainable AI (XAI) & Web Interface:** Includes an interactive web application (`app.py`) with visual explanations highlighting key retinal regions driving model predictions.

## Repository Structure
- `src/` — Model architectures, training loops, evaluation metrics, and threshold optimization modules
- `templates/` & `static/` — Web UI templates and styling for interactive inference and visualization
- `app.py` — Web application entry point
- `analyze_disease_improvement.py` — Per-class performance and threshold improvement analysis
- `check_dataset.py` — Dataset validation and class distribution checks
- `config.yaml` — Model hyperparameters and training configuration
- `requirements.txt` — Python dependencies

## Tech Stack
- **Deep Learning & Vision:** Python, PyTorch, OpenCV
- **Data & Evaluation:** NumPy, Pandas, Scikit-Learn
- **Web App:** Flask / HTML / CSS

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
2. Update dataset paths in config.yaml.
Run the web application:
```bash
python app.py
