# Step 1: Import required libraries
import streamlit as st
import pandas as pd
import numpy as np
import os
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score, roc_auc_score, roc_curve
)
import warnings
warnings.filterwarnings('ignore')

# Logger function
def log(message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}")

# Session state initialization
if "df" not in st.session_state:
    st.session_state.df = None
if "df_processed" not in st.session_state:
    st.session_state.df_processed = None
if "model" not in st.session_state:
    st.session_state.model = None
if "x_train" not in st.session_state:
    st.session_state.x_train = None
if "x_test" not in st.session_state:
    st.session_state.x_test = None
if "y_train" not in st.session_state:
    st.session_state.y_train = None
if "y_test" not in st.session_state:
    st.session_state.y_test = None
if "feature_names" not in st.session_state:
    st.session_state.feature_names = None

# Folder setup
base_dir = os.path.dirname(os.path.abspath(__file__))
models_dir = os.path.join(base_dir, "saved_models")
os.makedirs(models_dir, exist_ok=True)

log("Application started")

# Page config
st.set_page_config(page_title="Random Forest ML Pipeline", layout="wide")
st.title("🌲 Random Forest ML Project Pipeline")
st.markdown("---")

# =============================================================================
# STEP 1: Project Overview
# =============================================================================
st.header("🧭 Step 1: Project Overview")

intro_col1, intro_col2 = st.columns([2, 1])
with intro_col1:
    st.write(
        """
        This application guides you through a full Random Forest pipeline:
        **data loading → preprocessing → EDA → feature engineering → training → prediction → evaluation → model display**.
        """
    )
    st.info("Use the buttons below each step to proceed in order.")

with intro_col2:
    st.metric("Pipeline Steps", "10")
    st.metric("Model Type", "RandomForestClassifier")

st.markdown("---")

# Sidebar settings
st.sidebar.header("⚙️ Random Forest Settings")
n_estimators = st.sidebar.slider("Number of Trees", 10, 500, 100, 10)
max_depth = st.sidebar.slider("Max Depth", 1, 50, 10)
max_depth = None if max_depth == 50 else max_depth
min_samples_split = st.sidebar.slider("Min Samples Split", 2, 20, 2)
min_samples_leaf = st.sidebar.slider("Min Samples Leaf", 1, 20, 1)
criterion = st.sidebar.selectbox("Criterion", ["gini", "entropy"])
random_state = 42

st.sidebar.markdown("---")

# =============================================================================
# STEP 2: Load the dataset
# =============================================================================
st.header("📂 Step 2: Load the Dataset")

if st.button("Load RF Dataset"):
    try:
        # Look for RF datasets.csv in project data/raw folder
        rf_dataset_path = os.path.join(base_dir, "data", "raw", "RF datasets.csv")
        
        if os.path.exists(rf_dataset_path):
            st.session_state.df = pd.read_csv(rf_dataset_path)
            st.success("✅ Dataset loaded successfully!")
            st.info("This dataset contains employee data for predicting company attrition (target_left_company)")
            log(f"Dataset loaded from {rf_dataset_path}")
        else:
            st.error(f"❌ RF datasets.csv not found at {rf_dataset_path}")
            log(f"Dataset not found at {rf_dataset_path}")
    except Exception as e:
        st.error(f"❌ Error loading dataset: {str(e)}")
        log(f"Error loading dataset: {str(e)}")

if st.session_state.df is not None:
    st.write("**Dataset Preview:**")
    st.dataframe(st.session_state.df.head(10))
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Rows", st.session_state.df.shape[0])
    with col2:
        st.metric("Columns", st.session_state.df.shape[1])
    with col3:
        st.metric("Missing Values", st.session_state.df.isnull().sum().sum())

st.markdown("---")

# =============================================================================
# STEP 3: Data Preprocessing
# =============================================================================
if st.session_state.df is not None:
    st.header("🔧 Step 3: Data Preprocessing")
    
    df = st.session_state.df.copy()
    
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Data Types:**")
        st.write(df.dtypes)
    with col2:
        st.write("**Missing Values:**")
        st.write(df.isnull().sum())
    
    if st.button("Preprocess Data"):
        # Check for missing values
        if df.isnull().sum().sum() > 0:
            st.warning("⚠️ Missing values detected. Filling with mode/median...")
            for col in df.columns:
                if df[col].isnull().sum() > 0:
                    if df[col].dtype == 'object':
                        df[col].fillna(df[col].mode()[0], inplace=True)
                    else:
                        df[col].fillna(df[col].median(), inplace=True)
            log("Missing values handled")
        
        # Remove duplicates
        initial_rows = len(df)
        df = df.drop_duplicates()
        removed = initial_rows - len(df)
        if removed > 0:
            st.info(f"🗑️ Removed {removed} duplicate rows")
            log(f"Removed {removed} duplicates")
        
        st.session_state.df_processed = df
        st.success("✅ Data preprocessing completed!")
        log("Preprocessing completed")
    
    if st.session_state.df_processed is not None:
        st.write("**Preprocessed Data:**")
        st.dataframe(st.session_state.df_processed.head())

st.markdown("---")

# =============================================================================
# STEP 4: Exploratory Data Analysis (EDA)
# =============================================================================
if st.session_state.df_processed is not None:
    st.header("📊 Step 4: Exploratory Data Analysis (EDA)")
    
    df = st.session_state.df_processed
    
    tab1, tab2, tab3 = st.tabs(["📈 Statistical Summary", "📉 Visualizations", "🔗 Correlations"])
    
    with tab1:
        st.subheader("Statistical Summary")
        st.dataframe(df.describe())
        
        st.subheader("Value Counts")
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        if categorical_cols:
            selected_col = st.selectbox("Select column:", categorical_cols)
            st.write(df[selected_col].value_counts())
    
    with tab2:
        st.subheader("Distributions")
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if numeric_cols:
            selected_features = st.multiselect(
                "Select features to visualize:",
                numeric_cols,
                default=numeric_cols[:min(4, len(numeric_cols))]
            )
            
            if selected_features:
                n_cols = 2
                n_rows = (len(selected_features) + 1) // 2
                fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 4*n_rows))
                axes = axes.flatten() if n_rows > 1 else [axes] if n_rows == 1 else axes
                
                for idx, col in enumerate(selected_features):
                    if idx < len(axes):
                        axes[idx].hist(df[col].dropna(), bins=30, edgecolor='black', alpha=0.7, color='forestgreen')
                        axes[idx].set_title(f'Distribution of {col}')
                        axes[idx].set_xlabel(col)
                        axes[idx].set_ylabel('Frequency')
                        axes[idx].grid(True, alpha=0.3)
                
                for idx in range(len(selected_features), len(axes)):
                    axes[idx].axis('off')
                
                plt.tight_layout()
                st.pyplot(fig)
    
    with tab3:
        st.subheader("Correlation Matrix")
        numeric_df = df.select_dtypes(include=[np.number])
        if not numeric_df.empty and len(numeric_df.columns) > 1:
            fig, ax = plt.subplots(figsize=(12, 10))
            sns.heatmap(numeric_df.corr(), annot=True, cmap="RdYlGn", fmt=".2f", ax=ax, center=0)
            ax.set_title("Feature Correlation Matrix")
            st.pyplot(fig)

st.markdown("---")

# =============================================================================
# STEP 5: Feature Engineering
# =============================================================================
if st.session_state.df_processed is not None:
    st.header("⚙️ Step 5: Feature Engineering")
    
    df = st.session_state.df_processed.copy()
    
    # Select target variable
    target = st.selectbox("Select Target Variable:", df.columns, 
                         index=len(df.columns)-1)
    
    if st.button("Engineer Features"):
        try:
            # Separate features and target
            y = df[target].copy()
            X = df.drop(columns=[target])
            
            st.write(f"**Target Variable:** {target}")
            st.write(f"**Target Distribution:**")
            st.write(y.value_counts())
            
            # Handle categorical features
            categorical_features = X.select_dtypes(include=['object']).columns.tolist()
            
            if categorical_features:
                st.info(f"🔄 Encoding categorical features: {categorical_features}")
                
                # One-Hot Encoding
                ohe = OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore')
                ohe_df = pd.DataFrame(
                    ohe.fit_transform(X[categorical_features]),
                    columns=ohe.get_feature_names_out(categorical_features),
                    index=X.index
                )
                X = pd.concat([X.drop(columns=categorical_features), ohe_df], axis=1)
                log(f"One-hot encoded: {categorical_features}")
            
            # Store in session state
            st.session_state.X = X
            st.session_state.y = y
            st.session_state.feature_names = list(X.columns)
            
            st.success("✅ Feature engineering completed!")
            st.write(f"**Final Features ({len(X.columns)}):**")
            st.write(list(X.columns))
            
            # Show feature matrix
            st.write("**Feature Matrix Preview:**")
            st.dataframe(X.head())
            
            log("Feature engineering completed")
            
        except Exception as e:
            st.error(f"❌ Error in feature engineering: {str(e)}")
            log(f"Error in feature engineering: {str(e)}")

st.markdown("---")

# =============================================================================
# STEP 6: Train and Test Splitting
# =============================================================================
if 'X' in st.session_state and st.session_state.X is not None:
    st.header("✂️ Step 6: Train and Test Splitting")
    
    test_size = st.slider("Test Set Size (%)", 10, 40, 20) / 100
    
    if st.button("Split Data"):
        try:
            X = st.session_state.X
            y = st.session_state.y
            
            # Split the data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state, stratify=y
            )
            
            # Store in session state
            st.session_state.x_train = X_train
            st.session_state.x_test = X_test
            st.session_state.y_train = y_train
            st.session_state.y_test = y_test
            
            st.success("✅ Data split completed!")
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Training Samples", len(X_train))
                st.write("**Training Set Class Distribution:**")
                st.write(y_train.value_counts())
            with col2:
                st.metric("Test Samples", len(X_test))
                st.write("**Test Set Class Distribution:**")
                st.write(y_test.value_counts())
            
            log(f"Data split: Train={len(X_train)}, Test={len(X_test)}")
            
        except Exception as e:
            st.error(f"❌ Error splitting data: {str(e)}")
            log(f"Error splitting data: {str(e)}")

st.markdown("---")

# =============================================================================
# STEP 7: Train Model
# =============================================================================
if st.session_state.x_train is not None:
    st.header("🎓 Step 7: Train Model")
    
    st.write("**Model Configuration:**")
    config_col1, config_col2, config_col3 = st.columns(3)
    with config_col1:
        st.write(f"- Trees: {n_estimators}")
        st.write(f"- Max Depth: {max_depth}")
    with config_col2:
        st.write(f"- Min Samples Split: {min_samples_split}")
        st.write(f"- Min Samples Leaf: {min_samples_leaf}")
    with config_col3:
        st.write(f"- Criterion: {criterion}")
        st.write(f"- Random State: {random_state}")
    
    if st.button("🚀 Train Random Forest Model"):
        try:
            with st.spinner("Training Random Forest model..."):
                # Initialize model
                model = RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_split=min_samples_split,
                    min_samples_leaf=min_samples_leaf,
                    criterion=criterion,
                    random_state=random_state,
                    n_jobs=-1
                )
                
                # Train model
                model.fit(st.session_state.x_train, st.session_state.y_train)
                
                # Store model
                st.session_state.model = model
                
                st.success("✅ Model trained successfully!")
                
                # Training accuracy
                train_score = model.score(st.session_state.x_train, st.session_state.y_train)
                st.metric("Training Accuracy", f"{train_score:.4f}")
                
                log("Model trained successfully")
                
        except Exception as e:
            st.error(f"❌ Error training model: {str(e)}")
            log(f"Error training model: {str(e)}")

st.markdown("---")

# =============================================================================
# STEP 8: Predict Model
# =============================================================================
if st.session_state.model is not None:
    st.header("🔮 Step 8: Predict Model")
    
    model = st.session_state.model
    X_test = st.session_state.x_test
    y_test = st.session_state.y_test
    
    if st.button("Make Predictions"):
        try:
            # Make predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)
            
            # Store predictions
            st.session_state.y_pred = y_pred
            st.session_state.y_pred_proba = y_pred_proba
            
            st.success("✅ Predictions completed!")
            
            # Show sample predictions
            st.subheader("Sample Predictions")
            n_samples = min(10, len(X_test))
            
            comparison_df = pd.DataFrame({
                'Actual': y_test.iloc[:n_samples].values,
                'Predicted': y_pred[:n_samples],
                'Match': y_test.iloc[:n_samples].values == y_pred[:n_samples]
            })
            comparison_df['Match'] = comparison_df['Match'].map({True: '✅', False: '❌'})
            
            st.dataframe(comparison_df)
            
            log("Predictions generated")
            
        except Exception as e:
            st.error(f"❌ Error making predictions: {str(e)}")
            log(f"Error making predictions: {str(e)}")

st.markdown("---")

# =============================================================================
# STEP 9: Model Evaluation Metrics
# =============================================================================
if 'y_pred' in st.session_state and st.session_state.y_pred is not None:
    st.header("📈 Step 9: Model Evaluation Metrics")
    
    y_test = st.session_state.y_test
    y_pred = st.session_state.y_pred
    y_pred_proba = st.session_state.y_pred_proba
    model = st.session_state.model
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    # Display metrics
    st.subheader("📊 Performance Metrics")
    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
    
    with metric_col1:
        st.metric("Accuracy", f"{accuracy:.4f}", 
                 delta=f"{(accuracy - 0.5):.4f}" if accuracy > 0.5 else f"{(accuracy - 0.5):.4f}")
    with metric_col2:
        st.metric("Precision", f"{precision:.4f}")
    with metric_col3:
        st.metric("Recall", f"{recall:.4f}")
    with metric_col4:
        st.metric("F1-Score", f"{f1:.4f}")
    
    # Confusion Matrix
    st.subheader("🎯 Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', ax=ax, 
                cbar_kws={'label': 'Count'})
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_title('Confusion Matrix', fontsize=14)
    st.pyplot(fig)
    
    # Classification Report
    st.subheader("📋 Classification Report")
    report = classification_report(y_test, y_pred, output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df.style.highlight_max(axis=0, subset=['precision', 'recall', 'f1-score']))
    
    # Feature Importance
    st.subheader("🌟 Feature Importance")
    
    feature_importance = pd.DataFrame({
        'feature': st.session_state.feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        fig, ax = plt.subplots(figsize=(10, max(6, len(feature_importance.head(15)) * 0.4)))
        top_n = min(15, len(feature_importance))
        sns.barplot(
            data=feature_importance.head(top_n),
            x='importance',
            y='feature',
            ax=ax,
            palette='Greens_r'
        )
        ax.set_title(f'Top {top_n} Most Important Features')
        ax.set_xlabel('Importance Score')
        plt.tight_layout()
        st.pyplot(fig)
    
    with col2:
        st.write("**Top 10 Features:**")
        st.dataframe(feature_importance.head(10))
    
    # ROC Curve (for binary classification)
    if len(np.unique(y_test)) == 2:
        st.subheader("📉 ROC Curve")
        
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba[:, 1])
        roc_auc = roc_auc_score(y_test, y_pred_proba[:, 1])
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(fpr, tpr, color='forestgreen', lw=2, 
               label=f'ROC Curve (AUC = {roc_auc:.4f})')
        ax.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--', 
               label='Random Classifier')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('Receiver Operating Characteristic (ROC) Curve')
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        
        st.metric("ROC AUC Score", f"{roc_auc:.4f}")
    
    log("Model evaluation completed")

st.markdown("---")

# =============================================================================
# STEP 10: Display Model
# =============================================================================
if st.session_state.model is not None:
    st.header("🧠 Step 10: Display Model")

    model = st.session_state.model

    st.subheader("Model Overview")
    overview_col1, overview_col2, overview_col3 = st.columns(3)
    with overview_col1:
        st.metric("Model Type", "RandomForestClassifier")
        st.metric("Number of Trees", len(model.estimators_))
    with overview_col2:
        st.metric("Number of Features", len(st.session_state.feature_names))
        st.metric("Classes", len(model.classes_))
    with overview_col3:
        st.metric("Criterion", model.get_params().get("criterion", ""))
        st.metric("Max Depth", model.get_params().get("max_depth", "None"))

    st.subheader("Model Summary")
    with st.expander("Show model object", expanded=False):
        st.write(model)

    st.subheader("Model Parameters")
    params_df = pd.DataFrame(
        sorted(model.get_params().items(), key=lambda x: x[0]),
        columns=["Parameter", "Value"]
    )
    st.dataframe(params_df, use_container_width=True, hide_index=True)

    st.subheader("Model Details")
    detail_col1, detail_col2 = st.columns(2)
    with detail_col1:
        st.write("**Class Labels:**")
        st.dataframe(pd.DataFrame({"Label": model.classes_}), use_container_width=True, hide_index=True)
    with detail_col2:
        st.write("**Features Used:**")
        st.dataframe(
            pd.DataFrame({"Feature": st.session_state.feature_names}),
            use_container_width=True,
            height=280,
            hide_index=True
        )

st.markdown("---")

# Footer
st.sidebar.markdown("---")
st.sidebar.info("🌲 Random Forest ML Pipeline\n\nBuilt with Streamlit")
st.sidebar.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

log("Application running")
