## Overview

This project builds a polynomial regression model to predict **heating** and **cooling**
energy loads of residential buildings using eight building features. It evaluates model
degrees (0–2) using k-fold cross-validation and reports mean absolute error, then visualizes
actual vs predicted values for both targets.

## What the Program Does
- Loads `energy_performance.csv` and separates features and targets (heating/cooling)
- Trains polynomial regression models using iterative optimization (linearization + parameter updates)
- Selects the best polynomial degree using k-fold cross-validation
- Evaluates final models using mean absolute difference and plots predicted vs actual loads

## How to Run
1. Place `energy_performance.csv` next to `run.py`
2. Install dependencies:
    - `pip install -r requirements.txt`
3. Run:
    - `python run.py`

## Notes
- I did not include the dataset file in this repository.
- The goal is to demonstrate the full regression workflow (model building, optimization, and validation).

## Author
Mohammed Al Hajri
