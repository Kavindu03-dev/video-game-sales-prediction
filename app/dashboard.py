"""
Streamlit dashboard for Video Game Sales Prediction.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from preprocess import preprocess_pipeline, load_data
from eda import (
    plot_sales_distribution, plot_sales_by_category, 
    plot_correlation_matrix, plot_sales_category_distribution,
    generate_summary_statistics
)
from model import train_and_evaluate_models, train_logistic_regression, train_random_forest
from utils import get_data_info, create_feature_summary


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="Video Game Sales Prediction",
        page_icon="🎮",
        layout="wide"
    )
    
    st.title("🎮 Video Game Sales Prediction Dashboard")
    st.markdown("---")
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page",
        ["Data Overview", "Exploratory Data Analysis", "Model Training", "Predictions"]
    )
    
    # Target type selection
    st.sidebar.markdown("---")
    st.sidebar.subheader("🎯 Target Variable Type")
    target_type = st.sidebar.selectbox(
        "Select prediction approach",
        ["Multi-class Classification (High/Medium/Low)", 
         "Binary Classification (Hit/Not Hit)", 
         "Regression (Exact Sales)"]
    )
    
    # Map selection to internal values
    target_mapping = {
        "Multi-class Classification (High/Medium/Low)": ("classification", "percentiles"),
        "Binary Classification (Hit/Not Hit)": ("classification", "threshold"),
        "Regression (Exact Sales)": ("regression", None)
    }
    
    selected_target_type, classification_method = target_mapping[target_type]
    
    # Load data
    @st.cache_data
    def load_dataset():
        data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'video_game_sales_2024.csv')
        return load_data(data_path)
    
    df = load_dataset()
    
    if page == "Data Overview":
        show_data_overview(df)
    elif page == "Exploratory Data Analysis":
        show_eda(df)
    elif page == "Model Training":
        show_model_training(df, selected_target_type, classification_method)
    elif page == "Predictions":
        show_predictions(df, selected_target_type)


def show_data_overview(df):
    """Display data overview page."""
    st.header("📊 Dataset Overview")
    
    # Basic info
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Games", len(df))
    
    with col2:
        st.metric("Unique Platforms", df['Platform'].nunique() if 'Platform' in df.columns else 'N/A')
    
    with col3:
        st.metric("Unique Genres", df['Genre'].nunique() if 'Genre' in df.columns else 'N/A')
    
    with col4:
        st.metric("Year Range", f"{df['Year_of_Release'].min()}-{df['Year_of_Release'].max()}" if 'Year_of_Release' in df.columns else 'N/A')
    
    # Dataset info
    st.subheader("Dataset Information")
    info = get_data_info(df)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Shape:**", info['shape'])
        st.write("**Memory Usage:**", f"{info['memory_usage'] / 1024**2:.2f} MB")
        st.write("**Numeric Columns:**", len(info['numeric_columns']))
        st.write("**Categorical Columns:**", len(info['categorical_columns']))
    
    with col2:
        st.write("**Missing Values:**")
        missing_df = pd.DataFrame({
            'Column': list(info['missing_values'].keys()),
            'Missing Count': list(info['missing_values'].values())
        })
        missing_df = missing_df[missing_df['Missing Count'] > 0]
        if not missing_df.empty:
            st.dataframe(missing_df, use_container_width=True)
        else:
            st.write("No missing values!")
    
    # Display sample data
    st.subheader("Sample Data")
    st.dataframe(df.head(10), use_container_width=True)
    
    # Data types
    st.subheader("Data Types")
    dtype_counts = df.dtypes.value_counts()
    fig = px.pie(values=dtype_counts.values, names=dtype_counts.index, 
                 title="Distribution of Data Types")
    st.plotly_chart(fig, use_container_width=True)


def show_eda(df):
    """Display exploratory data analysis page."""
    st.header("🔍 Exploratory Data Analysis")
    
    # Sales distribution
    st.subheader("Sales Distribution")
    sales_col = st.selectbox("Select sales column", 
                            ['Global_Sales', 'NA_Sales', 'EU_Sales', 'JP_Sales', 'Other_Sales'])
    
    if sales_col in df.columns:
        # Create distribution plot
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Histogram
        axes[0].hist(df[sales_col], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0].set_title(f'Distribution of {sales_col}')
        axes[0].set_xlabel('Sales (Millions)')
        axes[0].set_ylabel('Frequency')
        
        # Log scale histogram
        axes[1].hist(np.log1p(df[sales_col]), bins=50, alpha=0.7, color='lightcoral', edgecolor='black')
        axes[1].set_title(f'Distribution of {sales_col} (Log Scale)')
        axes[1].set_xlabel('Log(Sales + 1)')
        axes[1].set_ylabel('Frequency')
        
        st.pyplot(fig)
        
        # Sales statistics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Mean", f"{df[sales_col].mean():.2f}M")
        with col2:
            st.metric("Median", f"{df[sales_col].median():.2f}M")
        with col3:
            st.metric("Max", f"{df[sales_col].max():.2f}M")
        with col4:
            st.metric("Min", f"{df[sales_col].min():.2f}M")
    
    # Sales by category
    st.subheader("Sales by Category")
    category_col = st.selectbox("Select category", 
                               ['Platform', 'Genre', 'Publisher', 'Developer'])
    
    if category_col in df.columns:
        # Calculate mean sales by category
        category_sales = df.groupby(category_col)[sales_col].mean().sort_values(ascending=False).head(20)
        
        fig = px.bar(x=category_sales.index, y=category_sales.values,
                    title=f'Average {sales_col} by {category_col}',
                    labels={'x': category_col, 'y': f'Average {sales_col} (Millions)'})
        fig.update_xaxes(tickangle=45)
        st.plotly_chart(fig, use_container_width=True)
    
    # Correlation matrix
    st.subheader("Correlation Matrix")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 1:
        corr_matrix = df[numeric_cols].corr()
        
        fig = px.imshow(corr_matrix, 
                       text_auto=True, 
                       aspect="auto",
                       title="Correlation Matrix of Numeric Features")
        st.plotly_chart(fig, use_container_width=True)
    
    # Sales trends over time
    if 'Year_of_Release' in df.columns:
        st.subheader("Sales Trends Over Time")
        time_sales = df.groupby('Year_of_Release')[sales_col].mean().reset_index()
        
        fig = px.line(time_sales, x='Year_of_Release', y=sales_col,
                     title=f'{sales_col} Trends Over Time',
                     labels={'Year_of_Release': 'Year', sales_col: f'{sales_col} (Millions)'})
        st.plotly_chart(fig, use_container_width=True)


def show_model_training(df, target_type, classification_method):
    """Display model training page."""
    st.header("🤖 Model Training")
    
    # Display selected target type
    st.info(f"**Selected Approach:** {target_type.replace('_', ' ').title()}")
    if classification_method:
        st.info(f"**Classification Method:** {classification_method.title()}")
    
    # Preprocessing options
    st.subheader("Preprocessing Options")
    
    col1, col2 = st.columns(2)
    
    with col1:
        test_size = st.slider("Test Size", 0.1, 0.4, 0.2, 0.05)
        random_state = st.number_input("Random State", 1, 1000, 42)
    
    with col2:
        target_column = st.selectbox("Target Column", 
                                   ['total_sales', 'na_sales', 'jp_sales', 'pal_sales', 'other_sales'])
    
    # Preprocess data
    if st.button("Preprocess Data"):
        with st.spinner("Preprocessing data..."):
            try:
                # Run preprocessing pipeline
                processed_data = preprocess_pipeline(
                    os.path.join(os.path.dirname(__file__), '..', 'data', 'video_game_sales_2024.csv'),
                    target_type=target_type,
                    target_column=target_column,
                    classification_method=classification_method
                )
                
                st.session_state['processed_data'] = processed_data
                st.success("Data preprocessing completed!")
                
                # Show preprocessing results
                st.subheader("Preprocessing Results")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write(f"Training set shape: {processed_data['X_train'].shape}")
                    st.write(f"Test set shape: {processed_data['X_test'].shape}")
                    st.write(f"Number of features: {len(processed_data['feature_columns'])}")
                
                with col2:
                    st.write("Feature columns:")
                    st.write(processed_data['feature_columns'])
                
            except Exception as e:
                st.error(f"Error during preprocessing: {str(e)}")
    
    # Train models
    if 'processed_data' in st.session_state:
        st.subheader("Model Training")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("Train Logistic Regression"):
                with st.spinner("Training Logistic Regression..."):
                    try:
                        lr_model = train_logistic_regression(
                            st.session_state['processed_data']['X_train'],
                            st.session_state['processed_data']['y_train']
                        )
                        st.session_state['lr_model'] = lr_model
                        st.success("Logistic Regression trained successfully!")
                    except Exception as e:
                        st.error(f"Error training Logistic Regression: {str(e)}")
        
        with col2:
            if st.button("Train Random Forest"):
                with st.spinner("Training Random Forest..."):
                    try:
                        rf_model = train_random_forest(
                            st.session_state['processed_data']['X_train'],
                            st.session_state['processed_data']['y_train']
                        )
                        st.session_state['rf_model'] = rf_model
                        st.success("Random Forest trained successfully!")
                    except Exception as e:
                        st.error(f"Error training Random Forest: {str(e)}")
        
        # Model evaluation
        if 'lr_model' in st.session_state and 'rf_model' in st.session_state:
            st.subheader("Model Evaluation")
            
            if st.button("Evaluate Models"):
                with st.spinner("Evaluating models..."):
                    try:
                        from model import evaluate_model, compare_models
                        
                        # Evaluate individual models
                        lr_results = evaluate_model(
                            st.session_state['lr_model'],
                            st.session_state['processed_data']['X_test'],
                            st.session_state['processed_data']['y_test'],
                            "Logistic Regression"
                        )
                        
                        rf_results = evaluate_model(
                            st.session_state['rf_model'],
                            st.session_state['processed_data']['X_test'],
                            st.session_state['processed_data']['y_test'],
                            "Random Forest"
                        )
                        
                        # Compare models
                        models = [st.session_state['lr_model'], st.session_state['rf_model']]
                        model_names = ["Logistic Regression", "Random Forest"]
                        results, comparison_df = compare_models(
                            models,
                            st.session_state['processed_data']['X_test'],
                            st.session_state['processed_data']['y_test'],
                            model_names
                        )
                        
                        st.session_state['model_results'] = results
                        st.session_state['comparison_df'] = comparison_df
                        
                        # Display comparison
                        st.subheader("Model Comparison")
                        st.dataframe(comparison_df, use_container_width=True)
                        
                        # Plot comparison
                        fig = px.bar(comparison_df.reset_index(), 
                                   x='index', y='Accuracy',
                                   title='Model Accuracy Comparison')
                        st.plotly_chart(fig, use_container_width=True)
                        
                    except Exception as e:
                        st.error(f"Error during evaluation: {str(e)}")


def show_predictions(df, target_type):
    """Display predictions page."""
    st.header("🔮 Make Predictions")
    
    st.info(f"**Prediction Type:** {target_type.replace('_', ' ').title()}")
    
    # Placeholder for prediction interface
    st.subheader("Game Features Input")
    
    col1, col2 = st.columns(2)
    
    with col1:
        console = st.selectbox("Console", df['console'].unique() if 'console' in df.columns else ['N/A'])
        genre = st.selectbox("Genre", df['genre'].unique() if 'genre' in df.columns else ['N/A'])
        critic_score = st.number_input("Critic Score", 0.0, 10.0, 7.0, 0.1)
    
    with col2:
        publisher = st.selectbox("Publisher", df['publisher'].unique() if 'publisher' in df.columns else ['N/A'])
        developer = st.selectbox("Developer", df['developer'].unique() if 'developer' in df.columns else ['N/A'])
        release_year = st.number_input("Release Year", 1980, 2024, 2020)
    
    if st.button("Make Prediction"):
        if target_type == "classification":
            st.info("Classification prediction: This would predict High/Medium/Low or Hit/Not Hit based on the selected approach.")
        else:
            st.info("Regression prediction: This would predict exact sales values in millions.")
        
        st.warning("⚠️ Prediction functionality requires trained models. Please train models first in the Model Training page.")


if __name__ == "__main__":
    main()

