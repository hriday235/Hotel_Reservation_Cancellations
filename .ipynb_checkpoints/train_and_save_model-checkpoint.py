import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score
import joblib
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

# Import models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

def train_and_save_model():
    """
    This function trains the best model based on the notebook's logic
    and saves the entire pipeline (preprocessor + model) to a file.
    """
    print("Loading dataset...")
    # 1. Load Data
    try:
        df = pd.read_csv('Hotel Reservations.csv')
    except FileNotFoundError:
        print("\n--- ERROR ---")
        print("Dataset 'Hotel Reservations.csv' not found.")
        print("Please download the dataset and place it in the same directory as this script.")
        print("You can find it here: https://www.kaggle.com/datasets/ahsan81/hotel-reservations-classification-dataset")
        return

    print("Dataset loaded successfully.")

    # 2. Preprocessing Steps from Notebook
    print("Preparing data...")
    # Drop Booking_ID
    df = df.drop('Booking_ID', axis=1)

    # Define features (X) and target (y)
    X = df.drop('booking_status', axis=1)
    y = df['booking_status'].map({'Not_Canceled': 0, 'Canceled': 1})

    # Identify categorical and numerical features
    categorical_features = X.select_dtypes(include=['object']).columns
    numerical_features = X.select_dtypes(include=np.number).columns

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print("Data split into training and testing sets.")

    # 3. Create Preprocessing and Modeling Pipeline
    print("Building preprocessing and modeling pipelines...")
    # Create preprocessing pipelines for numerical and categorical features
    numerical_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown='ignore')

    # Create a preprocessor object using ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='passthrough'
    )

    # Define the models and their hyperparameter grids
    models = {
        'LogisticRegression': (LogisticRegression(max_iter=1000, random_state=42, solver='liblinear'), {
            'classifier__C': [0.01, 0.1, 1, 10],
            'classifier__penalty': ['l1', 'l2']
        }),
        'DecisionTree': (DecisionTreeClassifier(random_state=42), {
            'classifier__max_depth': [5, 10, 20, None],
            'classifier__min_samples_leaf': [1, 2, 4]
        }),
        'RandomForest': (RandomForestClassifier(random_state=42), {
            'classifier__n_estimators': [100, 200],
            'classifier__max_depth': [10, 20, None]
        }),
        'XGBoost': (XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42), {
            'classifier__n_estimators': [100, 200],
            'classifier__learning_rate': [0.01, 0.1],
            'classifier__max_depth': [3, 5, 7]
        })
    }
    
    best_model_pipeline = None
    best_roc_auc = 0
    best_model_name = ""

    # 4. Train models with GridSearchCV
    for name, (model, params) in models.items():
        print(f"\n--- Training {name} ---")
        
        # Create a full pipeline with preprocessor, SMOTE, and classifier
        pipeline = ImbPipeline(steps=[
            ('preprocessor', preprocessor),
            ('smote', SMOTE(random_state=42)),
            ('classifier', model)
        ])
        
        # Perform Grid Search
        grid_search = GridSearchCV(pipeline, params, cv=5, scoring='roc_auc', n_jobs=-1, verbose=1)
        grid_search.fit(X_train, y_train)
        
        # Evaluate on the test set
        y_pred_proba = grid_search.predict_proba(X_test)[:, 1]
        test_roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        print(f"Best parameters for {name}: {grid_search.best_params_}")
        print(f"Test ROC AUC for {name}: {test_roc_auc:.4f}")
        
        # Check if this is the best model so far
        if test_roc_auc > best_roc_auc:
            best_roc_auc = test_roc_auc
            best_model_pipeline = grid_search.best_estimator_
            best_model_name = name

    # 5. Save the Best Model Pipeline
    print(f"\n--- Best Overall Model: {best_model_name} ---")
    print(f"Saving the best model with Test ROC AUC: {best_roc_auc:.4f}")
    if best_model_pipeline:
        joblib.dump(best_model_pipeline, 'hotel_cancellation_pipeline.pkl')
        print("\n✅ Best model pipeline saved as 'hotel_cancellation_pipeline.pkl'")
    else:
        print("\nCould not determine the best model to save.")

if __name__ == '__main__':
    train_and_save_model()
