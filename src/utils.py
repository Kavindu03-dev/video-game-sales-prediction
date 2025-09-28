"""
Utility functions for the video game sales prediction project.
"""

import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime


def save_model(model, filepath, model_name="model"):
    """Save a trained model to disk."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    
    print(f"{model_name} saved to {filepath}")


def load_model(filepath, model_name="model"):
    """Load a trained model from disk."""
    with open(filepath, 'rb') as f:
        model = pickle.load(f)
    
    print(f"{model_name} loaded from {filepath}")
    return model


def save_preprocessing_artifacts(scaler, label_encoders, feature_columns, filepath):
    """Save preprocessing artifacts (scaler, encoders, feature names)."""
    artifacts = {
        'scaler': scaler,
        'label_encoders': label_encoders,
        'feature_columns': feature_columns,
        'timestamp': datetime.now()
    }
    
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    with open(filepath, 'wb') as f:
        pickle.dump(artifacts, f)
    
    print(f"Preprocessing artifacts saved to {filepath}")


def load_preprocessing_artifacts(filepath):
    """Load preprocessing artifacts."""
    with open(filepath, 'rb') as f:
        artifacts = pickle.load(f)
    
    print(f"Preprocessing artifacts loaded from {filepath}")
    return artifacts


def get_data_info(df):
    """Get basic information about the dataset."""
    info = {
        'shape': df.shape,
        'columns': list(df.columns),
        'dtypes': df.dtypes.to_dict(),
        'missing_values': df.isnull().sum().to_dict(),
        'memory_usage': df.memory_usage(deep=True).sum(),
        'numeric_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
        'categorical_columns': df.select_dtypes(include=['object']).columns.tolist()
    }
    
    return info


def print_data_info(df, title="Dataset Information"):
    """Print formatted dataset information."""
    print(f"=== {title} ===")
    print(f"Shape: {df.shape}")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    print(f"\nColumns ({len(df.columns)}):")
    for i, col in enumerate(df.columns, 1):
        dtype = df[col].dtype
        null_count = df[col].isnull().sum()
        print(f"  {i:2d}. {col:<20} ({dtype}) - {null_count} nulls")
    
    print(f"\nData types:")
    print(df.dtypes.value_counts())


def create_feature_summary(df, target_column=None):
    """Create a summary of features with statistics."""
    summary = []
    
    for col in df.columns:
        if col == target_column:
            continue
            
        col_info = {
            'feature': col,
            'dtype': str(df[col].dtype),
            'missing_count': df[col].isnull().sum(),
            'missing_pct': (df[col].isnull().sum() / len(df)) * 100,
            'unique_count': df[col].nunique()
        }
        
        if df[col].dtype in ['int64', 'float64']:
            col_info.update({
                'mean': df[col].mean(),
                'std': df[col].std(),
                'min': df[col].min(),
                'max': df[col].max(),
                'median': df[col].median()
            })
        else:
            col_info.update({
                'most_common': df[col].mode().iloc[0] if not df[col].mode().empty else None,
                'most_common_count': df[col].value_counts().iloc[0] if not df[col].empty else 0
            })
        
        summary.append(col_info)
    
    return pd.DataFrame(summary)


def detect_outliers_iqr(df, column, multiplier=1.5):
    """Detect outliers using IQR method."""
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    
    outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
    
    return outliers, lower_bound, upper_bound


def detect_outliers_zscore(df, column, threshold=3):
    """Detect outliers using Z-score method."""
    z_scores = np.abs((df[column] - df[column].mean()) / df[column].std())
    outliers = df[z_scores > threshold]
    
    return outliers


def calculate_correlation_with_target(df, target_column, method='pearson'):
    """Calculate correlation between features and target variable."""
    if df[target_column].dtype == 'object':
        # For categorical target, use correlation with encoded version
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        target_encoded = le.fit_transform(df[target_column])
        correlations = df.select_dtypes(include=[np.number]).corrwith(
            pd.Series(target_encoded, index=df.index), method=method
        )
    else:
        correlations = df.select_dtypes(include=[np.number]).corrwith(
            df[target_column], method=method
        )
    
    return correlations.sort_values(key=abs, ascending=False)


def create_model_summary(results_dict):
    """Create a summary of model results."""
    summary = []
    
    for model_name, results in results_dict.items():
        summary.append({
            'Model': model_name,
            'Accuracy': results['accuracy'],
            'Precision (Macro)': results['classification_report']['macro avg']['precision'],
            'Recall (Macro)': results['classification_report']['macro avg']['recall'],
            'F1-Score (Macro)': results['classification_report']['macro avg']['f1-score']
        })
    
    return pd.DataFrame(summary)


def log_experiment(model_name, model, results, params=None, filepath="experiments.log"):
    """Log experiment results to a file."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    log_entry = {
        'timestamp': timestamp,
        'model_name': model_name,
        'accuracy': results['accuracy'],
        'params': params or {},
        'classification_report': results['classification_report']
    }
    
    # Create log entry string
    log_string = f"\n{'='*50}\n"
    log_string += f"Timestamp: {timestamp}\n"
    log_string += f"Model: {model_name}\n"
    log_string += f"Accuracy: {results['accuracy']:.4f}\n"
    if params:
        log_string += f"Parameters: {params}\n"
    log_string += f"{'='*50}\n"
    
    # Append to log file
    with open(filepath, 'a') as f:
        f.write(log_string)
    
    print(f"Experiment logged to {filepath}")


def setup_logging():
    """Setup basic logging configuration."""
    import logging
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('video_game_ml.log'),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__)

