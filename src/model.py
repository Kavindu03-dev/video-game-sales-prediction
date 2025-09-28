"""
Machine learning model training and evaluation functions.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import cross_val_score, GridSearchCV
import matplotlib.pyplot as plt
import seaborn as sns


def train_logistic_regression(X_train, y_train, random_state=42):
    """Train a Logistic Regression model."""
    lr_model = LogisticRegression(random_state=random_state, max_iter=1000)
    lr_model.fit(X_train, y_train)
    return lr_model


def train_random_forest(X_train, y_train, random_state=42, n_estimators=100):
    """Train a Random Forest model."""
    rf_model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    return rf_model


def train_linear_regression(X_train, y_train):
    """Train a Linear Regression model."""
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    return lr_model


def train_ridge_regression(X_train, y_train, alpha=1.0):
    """Train a Ridge Regression model."""
    ridge_model = Ridge(alpha=alpha)
    ridge_model.fit(X_train, y_train)
    return ridge_model


def train_lasso_regression(X_train, y_train, alpha=1.0):
    """Train a Lasso Regression model."""
    lasso_model = Lasso(alpha=alpha)
    lasso_model.fit(X_train, y_train)
    return lasso_model


def train_random_forest_regressor(X_train, y_train, random_state=42, n_estimators=100):
    """Train a Random Forest Regressor model."""
    rf_model = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    return rf_model


def evaluate_model(model, X_test, y_test, model_name="Model", task_type="classification"):
    """Evaluate a model and return metrics."""
    # Make predictions
    y_pred = model.predict(X_test)
    
    if task_type == "classification":
        # Calculate accuracy
        accuracy = accuracy_score(y_test, y_pred)
        
        # Generate classification report
        report = classification_report(y_test, y_pred, output_dict=True)
        
        # Generate confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        print(f"=== {model_name} Evaluation (Classification) ===")
        print(f"Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        return {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': cm,
            'predictions': y_pred,
            'task_type': 'classification'
        }
    
    elif task_type == "regression":
        # Calculate regression metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"=== {model_name} Evaluation (Regression) ===")
        print(f"R² Score: {r2:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE: {mae:.4f}")
        print(f"MSE: {mse:.4f}")
        
        return {
            'r2_score': r2,
            'rmse': rmse,
            'mae': mae,
            'mse': mse,
            'predictions': y_pred,
            'task_type': 'regression'
        }
    
    else:
        raise ValueError("task_type must be 'classification' or 'regression'")


def plot_confusion_matrix(cm, class_names, model_name="Model"):
    """Plot confusion matrix."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'{model_name} - Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.show()


def plot_feature_importance(model, feature_names, model_name="Model", top_n=20):
    """Plot feature importance for tree-based models."""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]
        
        plt.figure(figsize=(10, 8))
        plt.title(f'{model_name} - Top {top_n} Feature Importance')
        plt.bar(range(top_n), importances[indices], color='steelblue', alpha=0.7)
        plt.xlabel('Features')
        plt.ylabel('Importance')
        plt.xticks(range(top_n), [feature_names[i] for i in indices], rotation=45)
        plt.tight_layout()
        plt.show()
        
        return importances
    else:
        print(f"{model_name} does not have feature_importances_ attribute")
        return None


def cross_validate_model(model, X, y, cv=5):
    """Perform cross-validation on a model."""
    cv_scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
    
    print(f"Cross-validation scores: {cv_scores}")
    print(f"Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return cv_scores


def hyperparameter_tuning_rf(X_train, y_train, param_grid=None, cv=3):
    """Perform hyperparameter tuning for Random Forest."""
    if param_grid is None:
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
    
    rf = RandomForestClassifier(random_state=42, n_jobs=-1)
    
    grid_search = GridSearchCV(
        rf, param_grid, cv=cv, scoring='accuracy', 
        n_jobs=-1, verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_


def compare_models(models, X_test, y_test, model_names):
    """Compare multiple models."""
    results = {}
    
    for model, name in zip(models, model_names):
        results[name] = evaluate_model(model, X_test, y_test, name)
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame({
        name: {
            'Accuracy': results[name]['accuracy'],
            'Precision (Macro)': results[name]['classification_report']['macro avg']['precision'],
            'Recall (Macro)': results[name]['classification_report']['macro avg']['recall'],
            'F1-Score (Macro)': results[name]['classification_report']['macro avg']['f1-score']
        }
        for name in model_names
    }).T
    
    print("\n=== MODEL COMPARISON ===")
    print(comparison_df.round(4))
    
    return results, comparison_df


def plot_model_comparison(comparison_df, metric='Accuracy'):
    """Plot model comparison for a specific metric."""
    plt.figure(figsize=(10, 6))
    bars = plt.bar(comparison_df.index, comparison_df[metric], 
                   color=['skyblue', 'lightcoral'], alpha=0.7)
    
    plt.title(f'Model Comparison - {metric}')
    plt.xlabel('Models')
    plt.ylabel(metric)
    plt.xticks(rotation=45)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                f'{height:.4f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()


def train_and_evaluate_models(X_train, X_test, y_train, y_test, feature_names, task_type="classification"):
    """Complete training and evaluation pipeline."""
    print(f"=== TRAINING MODELS ({task_type.upper()}) ===")
    
    if task_type == "classification":
        # Train classification models
        lr_model = train_logistic_regression(X_train, y_train)
        rf_model = train_random_forest(X_train, y_train)
        
        # Evaluate models
        lr_results = evaluate_model(lr_model, X_test, y_test, "Logistic Regression", "classification")
        rf_results = evaluate_model(rf_model, X_test, y_test, "Random Forest", "classification")
        
        # Plot confusion matrices
        class_names = sorted(y_test.unique())
        plot_confusion_matrix(lr_results['confusion_matrix'], class_names, "Logistic Regression")
        plot_confusion_matrix(rf_results['confusion_matrix'], class_names, "Random Forest")
        
        # Plot feature importance for Random Forest
        plot_feature_importance(rf_model, feature_names, "Random Forest")
        
        # Compare models
        models = [lr_model, rf_model]
        model_names = ["Logistic Regression", "Random Forest"]
        results, comparison_df = compare_models(models, X_test, y_test, model_names)
        
        # Plot comparison
        plot_model_comparison(comparison_df, 'Accuracy')
        
        return {
            'lr_model': lr_model,
            'rf_model': rf_model,
            'lr_results': lr_results,
            'rf_results': rf_results,
            'comparison_df': comparison_df
        }
    
    elif task_type == "regression":
        # Train regression models
        lr_model = train_linear_regression(X_train, y_train)
        ridge_model = train_ridge_regression(X_train, y_train)
        lasso_model = train_lasso_regression(X_train, y_train)
        rf_model = train_random_forest_regressor(X_train, y_train)
        
        # Evaluate models
        lr_results = evaluate_model(lr_model, X_test, y_test, "Linear Regression", "regression")
        ridge_results = evaluate_model(ridge_model, X_test, y_test, "Ridge Regression", "regression")
        lasso_results = evaluate_model(lasso_model, X_test, y_test, "Lasso Regression", "regression")
        rf_results = evaluate_model(rf_model, X_test, y_test, "Random Forest Regressor", "regression")
        
        # Plot feature importance for Random Forest
        plot_feature_importance(rf_model, feature_names, "Random Forest Regressor")
        
        # Compare models
        models = [lr_model, ridge_model, lasso_model, rf_model]
        model_names = ["Linear Regression", "Ridge Regression", "Lasso Regression", "Random Forest Regressor"]
        results, comparison_df = compare_regression_models(models, X_test, y_test, model_names)
        
        # Plot comparison
        plot_model_comparison(comparison_df, 'R² Score')
        
        return {
            'lr_model': lr_model,
            'ridge_model': ridge_model,
            'lasso_model': lasso_model,
            'rf_model': rf_model,
            'lr_results': lr_results,
            'ridge_results': ridge_results,
            'lasso_results': lasso_results,
            'rf_results': rf_results,
            'comparison_df': comparison_df
        }
    
    else:
        raise ValueError("task_type must be 'classification' or 'regression'")


def compare_regression_models(models, X_test, y_test, model_names):
    """Compare multiple regression models."""
    results = {}
    
    for model, name in zip(models, model_names):
        results[name] = evaluate_model(model, X_test, y_test, name, "regression")
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame({
        name: {
            'R² Score': results[name]['r2_score'],
            'RMSE': results[name]['rmse'],
            'MAE': results[name]['mae'],
            'MSE': results[name]['mse']
        }
        for name in model_names
    }).T
    
    print("\n=== REGRESSION MODEL COMPARISON ===")
    print(comparison_df.round(4))
    
    return results, comparison_df

