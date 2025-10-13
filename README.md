# MovieLens Recommendation System

## Overview
This project implements a **personalized movie recommendation system** using the **MovieLens 100K dataset**.  
It includes both **Neural Collaborative Filtering (NCF)** for deep learning-based recommendations and traditional **baseline models** (Global Mean, SVD, k-NN) for comparison.

**Key features:**
- NCF model with user and movie embeddings and MLP layers
- Baseline models using Surprise library
- Evaluation using **RMSE**, **Precision@K**, and **Recall@K**
- Preprocessing and mapping of MovieLens IDs to consecutive indices
- Top-K recommendation generation for individual users

---

## Project Structure
 - `main.py` - Main script to train, evaluate, and generate recommendations
 - `preprocess.py` - Preprocess MovieLens 100K dataset
 - `ncf.py` - NCF model definition
 - `train_ncf.py` - Training and rmse evaluation function for NCF
 - `movie_lens_dataset.py` - PyTorch Dataset and DataLoader utilities
 - `evaluation.py` - Precision@K and Recall@K evaluation
 - `baseline.py` - Baseline recommender models (Global Mean, SVD, k-NN)
 - **processed/** - Preprocessed CSV datasets and metadata
 - **data/** - Raw MovieLens 100K dataset
 - `requirements.txt` - Python dependencies
 
 ---

## Installation

1. Clone the repository:
```bash
git clone https://github.com/davidstakic/movie-recommendation-system.git
cd movie-recommendation-system
```
2. (Optional but recommended) Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate   # Linux/macOS
venv\Scripts\activate      # Windows
```
3. Install dependencies:
```bash
pip install -r requirements.txt
```
---

## Usage
Run main script:
```bash
python main.py
```
This script will:
 - Preprocess the dataset (if not already done)
 - Train the NCF model
 - Evaluate all models (NCF + baselines) with RMSE, Precision@K, Recall@K
 - Ask for a user ID and K to generate **personalized top-K recommendations**

---

## Configuration
 - **Batch size, learning rate, epochs, embedding size, hidden layers** can be adjusted in `train_ncf.py` and `main.py`.
 - **Top-K recommendations:** You can input any K at runtime when prompted.

 ---

 ## Dependencies

Key Python libraries:
 - `torch`
 - `numpy`
 - `pandas`
 - `scikit-learn`
 - `tqdm`
 - `scikit-surprise`

---

## Results

Example of evaluation output:

| Model       | RMSE   | Precision@10 | Recall@10 |
| ----------- | ------ | ------------ | --------- |
| NCF         | 0.9588 | 0.0355       | 0.0335    |
| Global Mean | 1.1284 | 0.0298       | 0.0298    |
| SVD         | 0.9687 | 0.0491       | 0.0505    |
| k-NN        | 1.0088 | 0.0004       | 0.0006    |

---
## License

MIT License
