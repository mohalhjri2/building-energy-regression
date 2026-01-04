#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 22 19:23:45 2024

@author: mohammedalhajri
"""

import pandas as pd
import numpy as np
import math
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt

# Task 1: Data Pre-processing and Visualization
def task1_preprocessing(file_path):
    # Load the dataset, split features and targets, and calculate min/max heating and cooling loads.
    data = pd.read_csv(file_path)

    # Separate features and targets
    features = data.iloc[:, :-2].to_numpy()  # Features: All except the last two columns
    targets = data.iloc[:, -2:].to_numpy()  # Targets: Heating and cooling loads (last two columns)

    # Calculate min and max for heating and cooling loads
    heating_min = targets[:, 0].min()
    heating_max = targets[:, 0].max()
    cooling_min = targets[:, 1].min()
    cooling_max = targets[:, 1].max()

    # Return processed data and stats
    return features, targets, {
        "heating_min": heating_min,
        "heating_max": heating_max,
        "cooling_min": cooling_min,
        "cooling_max": cooling_max
    }

# Task 2: Polynomial Regression Model
def task2_polynomial_model(degree, features, coefficients):
    # Generate predictions using a polynomial regression model.
    if features.ndim == 1:
        features = features[:, None]

    # Number of samples and features
    n_samples, n_features = features.shape
    terms = []

    # Generate polynomial terms up to the specified degree
    for d in range(degree + 1):
        for combination in np.ndindex(*(d + 1 for _ in range(n_features))):
            if sum(combination) == d:  # Include terms matching the current degree
                term = np.prod(features**np.array(combination), axis=1)
                terms.append(term)

    # Create design matrix from generated terms
    design_matrix = np.column_stack(terms)

    # Ensure coefficient vector size matches the design matrix
    if len(coefficients) != design_matrix.shape[1]:
        raise ValueError("Mismatch between coefficients and design matrix size.")

    # Return predictions
    return design_matrix @ coefficients

def task2_parameter_vector_size(degree, num_features):
    # Calculate the size of the coefficient vector for the polynomial model.
    size = 0
    for d in range(degree + 1):
        size += math.comb(num_features + d - 1, d)  # Combinations for all terms of degree d
    return size

# Task 3: Linearization
def task3_linearization(degree, features, coefficients, epsilon=1e-5):
    # Step 1: Call the polynomial model function from Task 2
    # to calculate the predictions at the current coefficients.
    # This gives the target vector for the current coefficients.
    predictions = task2_polynomial_model(degree, features, coefficients)

    # Step 2: Initialize the Jacobian matrix.
    # The Jacobian is of size (n_samples, n_coefficients), where each row
    # corresponds to the gradient of the model prediction for a single feature.
    n_samples, n_coefficients = len(predictions), len(coefficients)
    jacobian = np.zeros((n_samples, n_coefficients))

    # Step 3: Compute the partial derivatives for the Jacobian
    # using numerical differentiation. Each coefficient is perturbed
    # slightly, and the resulting predictions are used to compute the
    # gradient with respect to that coefficient.
    for i in range(n_coefficients):
        perturbed_coefficients = coefficients.copy()
        perturbed_coefficients[i] += epsilon  # Apply small perturbation
        perturbed_predictions = task2_polynomial_model(degree, features, perturbed_coefficients)

        # Compute the derivative using the finite difference formula:
        # (perturbed_predictions - predictions) / epsilon
        jacobian[:, i] = (perturbed_predictions - predictions) / epsilon

    # Return the predictions and the Jacobian matrix.
    return predictions, jacobian


# Task 4: Parameter Update
def task4_parameter_update(training_targets, predictions, jacobian, regularization=1e-5):
    # Step 1: Calculate residuals
    # Residuals represent the difference between the actual target values (training_targets)
    # and the predicted target values (predictions). These are the errors the model needs to correct.
    residuals = training_targets - predictions  # Calculate residuals

    # Step 2: Calculate the normal equation matrix
    # The normal equation matrix is calculated as the product of the transpose of the Jacobian
    # and the Jacobian itself. A regularization term (lambda * identity matrix) is added to the
    # diagonal to prevent the matrix from being singular (ill-conditioned).
    normal_eq_matrix = jacobian.T @ jacobian + regularization * np.eye(jacobian.shape[1])  # Add regularization

    # Step 3: Calculate the right-hand side (RHS) of the normal equation
    # The RHS is the product of the transpose of the Jacobian and the residuals.
    rhs = jacobian.T @ residuals  # Compute RHS of the normal equation

    # Step 4: Solve the normal equation to obtain the parameter update
    # Use numpy's linear solver to compute the parameter update vector.
    return np.linalg.solve(normal_eq_matrix, rhs)


# Task 5: Regression Training
def task5_train_regression_model(degree, features, targets, max_iterations=100, tolerance=1e-6):
    # Step 1: Initialize the parameter vector (coefficients) with zeros
    # The size of the coefficient vector is determined by the degree of the polynomial
    # and the number of features in the dataset.
    num_features = features.shape[1]
    coeff_size = task2_parameter_vector_size(degree, num_features)
    coefficients = np.zeros(coeff_size)  # Initialize coefficients with zeros

    # Step 2: Iterative procedure alternating between linearization and parameter updates
    for iteration in range(max_iterations):
        # Call the linearization function (Task 3) to compute predictions and Jacobian matrix
        predictions, jacobian = task3_linearization(degree, features, coefficients)

        # Call the parameter update function (Task 4) to compute the parameter updates
        parameter_updates = task4_parameter_update(targets, predictions, jacobian)

        # Update the coefficients by adding the parameter updates
        coefficients += parameter_updates

        # Step 3: Check for convergence
        # Convergence is achieved if the norm of the parameter updates is less than the tolerance
        if np.linalg.norm(parameter_updates) < tolerance:
            break

    # Return the optimized coefficient vector
    return coefficients


# Task 6: Cross-Validation
def task6_cross_validate_model(degree, features, targets, k=5):
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    absolute_differences = []

    for train_index, test_index in kf.split(features):
        train_features, test_features = features[train_index], features[test_index]
        train_targets, test_targets = targets[train_index], targets[test_index]
        optimized_coefficients = task5_train_regression_model(degree, train_features, train_targets)
        predictions = task2_polynomial_model(degree, test_features, optimized_coefficients)

        # Calculate mean absolute difference for the fold
        fold_difference = np.mean(np.abs(test_targets - predictions))
        absolute_differences.append(fold_difference)

    return np.mean(absolute_differences)

# Task 6: Model Selection
def task6_model_selection(features, targets, degrees):
    results = {}

    for degree in degrees:
        mean_diff = task6_cross_validate_model(degree, features, targets)
        results[degree] = mean_diff

    optimal_degree = min(results, key=results.get)
    return results, optimal_degree


# Task 7: Evaluation and Visualization
def task7_evaluate_and_visualize(features, targets, optimal_degree_heating, optimal_degree_cooling):
    # Train models for heating and cooling
    heating_coefficients = task5_train_regression_model(optimal_degree_heating, features, targets[:, 0])
    cooling_coefficients = task5_train_regression_model(optimal_degree_cooling, features, targets[:, 1])

    # Predict using trained models
    heating_predictions = task2_polynomial_model(optimal_degree_heating, features, heating_coefficients)
    cooling_predictions = task2_polynomial_model(optimal_degree_cooling, features, cooling_coefficients)

    # Calculate mean absolute differences
    heating_difference = np.mean(np.abs(targets[:, 0] - heating_predictions))
    cooling_difference = np.mean(np.abs(targets[:, 1] - cooling_predictions))

    # Visualization of results
    plt.figure(figsize=(12, 5))

    # Scatter plot for heating load
    plt.subplot(1, 2, 1)
    plt.scatter(targets[:, 0], heating_predictions, alpha=0.6, edgecolor='k')
    plt.plot([targets[:, 0].min(), targets[:, 0].max()],
             [targets[:, 0].min(), targets[:, 0].max()], 'r--', label="Ideal Fit")
    plt.title('Heating Load: Actual vs Predicted')
    plt.xlabel('Actual Heating Load')
    plt.ylabel('Predicted Heating Load')
    plt.legend()

    # Scatter plot for cooling load
    plt.subplot(1, 2, 2)
    plt.scatter(targets[:, 1], cooling_predictions, alpha=0.6, edgecolor='k')
    plt.plot([targets[:, 1].min(), targets[:, 1].max()],
             [targets[:, 1].min(), targets[:, 1].max()], 'r--', label="Ideal Fit")
    plt.title('Cooling Load: Actual vs Predicted')
    plt.xlabel('Actual Cooling Load')
    plt.ylabel('Predicted Cooling Load')
    plt.legend()

    plt.tight_layout()
    plt.show()

    return heating_difference, cooling_difference


# Main Function
def main():
    # Task 1: Load data and calculate statistics
    file_path = 'energy_performance.csv'
    features, targets, stats = task1_preprocessing(file_path)

    print("\n--- Dataset Statistics ---")
    print(f"Heating Load: Min = {stats['heating_min']:.2f}, Max = {stats['heating_max']:.2f}")
    print(f"Cooling Load: Min = {stats['cooling_min']:.2f}, Max = {stats['cooling_max']:.2f}")

    # Task 6: Model selection
    print("\n--- Degree Evaluation Results ---")

    # Heating load model selection
    heating_results, optimal_degree_heating = task6_model_selection(features, targets[:, 0], degrees=[0, 1, 2])
    print("\nHeating Load:")
    for degree, mean_diff in heating_results.items():
        print(f"  Degree {degree}: Mean Absolute Difference = {mean_diff:.4f}")
    print(f"  Best Degree: {optimal_degree_heating}")

    # Cooling load model selection
    cooling_results, optimal_degree_cooling = task6_model_selection(features, targets[:, 1], degrees=[0, 1, 2])
    print("\nCooling Load:")
    for degree, mean_diff in cooling_results.items():
        print(f"  Degree {degree}: Mean Absolute Difference = {mean_diff:.4f}")
    print(f"  Best Degree: {optimal_degree_cooling}")

    # Task 7: Evaluate and visualize results
    print("\n--- Final Evaluation ---")
    heating_diff, cooling_diff = task7_evaluate_and_visualize(features, targets,
                                                              optimal_degree_heating, optimal_degree_cooling)
    print(f"Mean Absolute Difference (Heating): {heating_diff:.4f}")
    print(f"Mean Absolute Difference (Cooling): {cooling_diff:.4f}")

if __name__ == "__main__":
    main()
