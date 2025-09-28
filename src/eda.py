"""
Exploratory Data Analysis functions for video game sales prediction.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def plot_sales_distribution(df, sales_column='Global_Sales'):
    """Plot distribution of sales."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Histogram
    axes[0].hist(df[sales_column], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0].set_title(f'Distribution of {sales_column}')
    axes[0].set_xlabel('Sales (Millions)')
    axes[0].set_ylabel('Frequency')
    
    # Log scale histogram
    axes[1].hist(np.log1p(df[sales_column]), bins=50, alpha=0.7, color='lightcoral', edgecolor='black')
    axes[1].set_title(f'Distribution of {sales_column} (Log Scale)')
    axes[1].set_xlabel('Log(Sales + 1)')
    axes[1].set_ylabel('Frequency')
    
    plt.tight_layout()
    plt.show()


def plot_sales_by_category(df, category_column, sales_column='Global_Sales'):
    """Plot sales by different categories."""
    plt.figure(figsize=(12, 6))
    
    # Calculate mean sales by category
    category_sales = df.groupby(category_column)[sales_column].mean().sort_values(ascending=False)
    
    # Create bar plot
    bars = plt.bar(range(len(category_sales)), category_sales.values, 
                   color='steelblue', alpha=0.7)
    
    plt.title(f'Average {sales_column} by {category_column}')
    plt.xlabel(category_column)
    plt.ylabel(f'Average {sales_column} (Millions)')
    plt.xticks(range(len(category_sales)), category_sales.index, rotation=45)
    
    # Add value labels on bars
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{height:.2f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()


def plot_correlation_matrix(df, numeric_columns=None):
    """Plot correlation matrix for numeric columns."""
    if numeric_columns is None:
        numeric_columns = df.select_dtypes(include=[np.number]).columns
    
    plt.figure(figsize=(10, 8))
    correlation_matrix = df[numeric_columns].corr()
    
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                square=True, fmt='.2f')
    plt.title('Correlation Matrix of Numeric Features')
    plt.tight_layout()
    plt.show()


def plot_sales_category_distribution(df, sales_category_column='sales_category'):
    """Plot distribution of sales categories."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Count plot
    category_counts = df[sales_category_column].value_counts()
    axes[0].bar(category_counts.index, category_counts.values, 
                color=['red', 'orange', 'green'], alpha=0.7)
    axes[0].set_title('Distribution of Sales Categories')
    axes[0].set_xlabel('Sales Category')
    axes[0].set_ylabel('Count')
    
    # Pie chart
    axes[1].pie(category_counts.values, labels=category_counts.index, 
                autopct='%1.1f%%', colors=['red', 'orange', 'green'])
    axes[1].set_title('Sales Categories Distribution')
    
    plt.tight_layout()
    plt.show()


def plot_feature_importance(feature_importance, feature_names, top_n=20):
    """Plot feature importance."""
    # Sort features by importance
    indices = np.argsort(feature_importance)[::-1][:top_n]
    
    plt.figure(figsize=(10, 8))
    plt.title(f'Top {top_n} Feature Importance')
    plt.bar(range(top_n), feature_importance[indices], color='steelblue', alpha=0.7)
    plt.xlabel('Features')
    plt.ylabel('Importance')
    plt.xticks(range(top_n), [feature_names[i] for i in indices], rotation=45)
    plt.tight_layout()
    plt.show()


def create_interactive_sales_plot(df, x_column, y_column='Global_Sales', 
                                color_column=None, size_column=None):
    """Create interactive plot using Plotly."""
    fig = px.scatter(df, x=x_column, y=y_column, 
                     color=color_column, size=size_column,
                     title=f'{y_column} vs {x_column}',
                     labels={x_column: x_column, y_column: f'{y_column} (Millions)'})
    
    fig.update_layout(
        width=800,
        height=600,
        showlegend=True
    )
    
    fig.show()


def plot_sales_trends(df, time_column='Year_of_Release', sales_column='Global_Sales'):
    """Plot sales trends over time."""
    # Group by time period and calculate mean sales
    time_sales = df.groupby(time_column)[sales_column].mean().reset_index()
    
    plt.figure(figsize=(12, 6))
    plt.plot(time_sales[time_column], time_sales[sales_column], 
             marker='o', linewidth=2, markersize=6)
    plt.title(f'{sales_column} Trends Over Time')
    plt.xlabel(time_column)
    plt.ylabel(f'Average {sales_column} (Millions)')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def generate_summary_statistics(df, sales_column='Global_Sales'):
    """Generate summary statistics for the dataset."""
    print("=== DATASET SUMMARY ===")
    print(f"Dataset shape: {df.shape}")
    print(f"Total games: {len(df)}")
    print(f"Unique platforms: {df['Platform'].nunique() if 'Platform' in df.columns else 'N/A'}")
    print(f"Unique genres: {df['Genre'].nunique() if 'Genre' in df.columns else 'N/A'}")
    print(f"Year range: {df['Year_of_Release'].min()}-{df['Year_of_Release'].max()}" if 'Year_of_Release' in df.columns else 'N/A')
    
    print(f"\n=== SALES STATISTICS ===")
    print(f"Total global sales: {df[sales_column].sum():.2f} million")
    print(f"Average sales per game: {df[sales_column].mean():.2f} million")
    print(f"Median sales: {df[sales_column].median():.2f} million")
    print(f"Max sales: {df[sales_column].max():.2f} million")
    print(f"Min sales: {df[sales_column].min():.2f} million")
    
    print(f"\n=== MISSING VALUES ===")
    missing_values = df.isnull().sum()
    missing_percent = (missing_values / len(df)) * 100
    missing_df = pd.DataFrame({
        'Missing Count': missing_values,
        'Missing %': missing_percent
    })
    print(missing_df[missing_df['Missing Count'] > 0])

