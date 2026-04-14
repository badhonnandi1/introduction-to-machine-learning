# Introduction to Machine Learning

A beginner-friendly collection of Python examples covering core machine learning concepts using [scikit-learn](https://scikit-learn.org/).

## Topics Covered

| File | Topic |
|------|-------|
| `01_linear_regression.py` | Supervised learning – predicting continuous values |
| `02_classification.py` | Supervised learning – classifying discrete categories |
| `03_clustering.py` | Unsupervised learning – grouping data with K-Means |
| `04_neural_network.py` | Neural networks – multi-layer perceptron basics |

## Prerequisites

- Python 3.8+
- Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Examples

Each script is self-contained and can be run directly:

```bash
python 01_linear_regression.py
python 02_classification.py
python 03_clustering.py
python 04_neural_network.py
```

## Concepts at a Glance

### Supervised Learning
The model learns from **labelled** training data (input → known output) and makes predictions on new, unseen data.

- **Regression** – output is a continuous number (e.g. house price).
- **Classification** – output is a discrete category (e.g. spam / not spam).

### Unsupervised Learning
The model discovers hidden patterns in **unlabelled** data without any predefined output.

- **Clustering** – group similar data points together (e.g. customer segments).

### Neural Networks
Loosely inspired by the human brain, neural networks learn by adjusting the strength of connections between layers of artificial neurons.

## Key ML Workflow

```
1. Collect & explore data
2. Pre-process & split into train / test sets
3. Choose and train a model
4. Evaluate performance (accuracy, MSE, …)
5. Tune hyper-parameters
6. Deploy
```
