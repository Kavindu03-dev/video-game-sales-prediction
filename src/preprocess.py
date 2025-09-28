"""
Data preprocessing functions for video game sales prediction.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split


def load_data(file_path):
    """Load the video game sales dataset."""
    return pd.read_csv(file_path)


def handle_missing_values(df):
    """Handle missing values in the dataset."""
    # Fill missing values in numeric columns with median
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    for col in numeric_columns:
        df[col].fillna(df[col].median(), inplace=True)
    
    # Fill missing values in categorical columns with mode
    categorical_columns = df.select_dtypes(include=['object']).columns
    for col in categorical_columns:
        df[col].fillna(df[col].mode()[0], inplace=True)
    
    return df


def encode_categorical_variables(df, categorical_columns):
    """Encode categorical variables using label encoding."""
    label_encoders = {}
    
    for col in categorical_columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
    
    return df, label_encoders


def create_sales_category(df, sales_column='total_sales', method='percentiles'):
    """
    Create categorical target variable based on sales.
    
    Args:
        df: DataFrame
        sales_column: Column name for sales data
        method: 'percentiles' for High/Medium/Low or 'threshold' for Hit/Not Hit
    
    Returns:
        DataFrame with new target column
    """
    if method == 'percentiles':
        # Calculate percentiles for High/Medium/Low classification
        q25 = df[sales_column].quantile(0.25)
        q75 = df[sales_column].quantile(0.75)
        
        def categorize_sales(sales):
            if sales <= q25:
                return 'Low'
            elif sales <= q75:
                return 'Medium'
            else:
                return 'High'
        
        df['sales_category'] = df[sales_column].apply(categorize_sales)
        print(f"Sales category thresholds:")
        print(f"  Low: ≤ {q25:.2f}M")
        print(f"  Medium: {q25:.2f}M - {q75:.2f}M")
        print(f"  High: > {q75:.2f}M")
        
    elif method == 'threshold':
        # Create binary Hit/Not Hit classification
        # Use median as threshold for Hit/Not Hit
        threshold = df[sales_column].median()
        
        def categorize_hit(sales):
            return 'Hit' if sales > threshold else 'Not Hit'
        
        df['sales_category'] = df[sales_column].apply(categorize_hit)
        print(f"Hit/Not Hit threshold: {threshold:.2f}M")
        print(f"  Hit: > {threshold:.2f}M")
        print(f"  Not Hit: ≤ {threshold:.2f}M")
    
    return df


def create_regression_target(df, sales_column='total_sales'):
    """Create regression target for exact sales prediction."""
    df['sales_target'] = df[sales_column]
    print(f"Regression target created: {sales_column}")
    print(f"Target range: {df['sales_target'].min():.2f}M - {df['sales_target'].max():.2f}M")
    return df


def prepare_features(df, target_column='sales_category', exclude_columns=None):
    """Prepare features for machine learning."""
    if exclude_columns is None:
        exclude_columns = [target_column, 'Name', 'Platform', 'Year_of_Release']
    
    # Select feature columns
    feature_columns = [col for col in df.columns if col not in exclude_columns]
    X = df[feature_columns]
    y = df[target_column]
    
    return X, y, feature_columns


def split_and_scale_data(X, y, test_size=0.2, random_state=42):
    """Split data into train/test sets and scale features."""
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def preprocess_pipeline(file_path, target_type='classification', target_column='total_sales', 
                       classification_method='percentiles'):
    """
    Complete preprocessing pipeline with different target types.
    
    Args:
        file_path: Path to the dataset
        target_type: 'classification' or 'regression'
        target_column: Column name for target variable
        classification_method: 'percentiles' for High/Medium/Low or 'threshold' for Hit/Not Hit
    
    Returns:
        Dictionary with processed data and metadata
    """
    # Load data
    df = load_data(file_path)
    
    # Handle missing values
    df = handle_missing_values(df)
    
    # Identify categorical columns (excluding target and specific columns)
    categorical_columns = df.select_dtypes(include=['object']).columns.tolist()
    exclude_from_encoding = ['title', 'console', 'release_date', 'last_update']
    categorical_columns = [col for col in categorical_columns if col not in exclude_from_encoding]
    
    # Encode categorical variables
    df, label_encoders = encode_categorical_variables(df, categorical_columns)
    
    # Create target variable based on type
    if target_type == 'classification':
        df = create_sales_category(df, target_column, method=classification_method)
        target_col = 'sales_category'
    elif target_type == 'regression':
        df = create_regression_target(df, target_column)
        target_col = 'sales_target'
    else:
        raise ValueError("target_type must be 'classification' or 'regression'")
    
    # Prepare features
    X, y, feature_columns = prepare_features(df, target_column=target_col)
    
    # Split and scale data
    X_train, X_test, y_train, y_test, scaler = split_and_scale_data(X, y)
    
    return {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'feature_columns': feature_columns,
        'scaler': scaler,
        'label_encoders': label_encoders,
        'processed_df': df,
        'target_type': target_type,
        'target_column': target_col
    }

