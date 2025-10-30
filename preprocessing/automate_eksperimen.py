"""
Automated Steel Industry Data Preprocessing
==========================================

This module contains functions to preprocess steel industry data exactly
as done in the Eksperimen_Habib_Fabri_Arrosyid_MSML.ipynb notebook.

Author: Automated preprocessing pipeline
Date: October 26, 2025
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import os


def load_data(file_path):
    """
    Load the steel industry dataset from CSV file.
    
    Parameters:
    -----------
    file_path : str
        Path to the CSV file
        
    Returns:
    --------
    pd.DataFrame
        Loaded dataframe
    """
    df = pd.read_csv(file_path)
    return df


def extract_time_features(df):
    """
    Extract time-based features from the date column.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe with 'date' column
        
    Returns:
    --------
    pd.DataFrame
        Dataframe with extracted time features
    """
    # Convert date to datetime and set as index
    df['date'] = pd.to_datetime(df['date'], format='%d/%m/%Y %H:%M')
    df = df.set_index('date')
    
    # Extract time-based features
    df['hour'] = df.index.hour  # Daily pattern
    df['day_of_week'] = df.index.dayofweek  # Weekly pattern: 0=Monday, 6=Sunday
    df['month'] = df.index.month  # Seasonal/yearly pattern
    df['day_of_year'] = df.index.dayofyear  # Day in year
    df['is_weekend'] = (df.index.dayofweek >= 5).astype(int)  # Flag 1 if Sat/Sun, 0 if weekday
    
    return df


def create_lag_features(df):
    """
    Create lag features for Usage_kWh.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe with Usage_kWh column
        
    Returns:
    --------
    pd.DataFrame
        Dataframe with lag features
    """
    # Lag features
    df['Usage_kWh_lag15min'] = df['Usage_kWh'].shift(1)  # 15 minutes ago
    df['Usage_kWh_lag30min'] = df['Usage_kWh'].shift(2)  # 30 minutes ago
    df['Usage_kWh_lag60min'] = df['Usage_kWh'].shift(4)  # 60 minutes ago
    
    # Seasonal lags (Daily): 1 day ago (96 intervals for 15-minute data)
    df['Usage_kWh_lag1day'] = df['Usage_kWh'].shift(96)
    
    # Seasonal lags (Weekly): 1 week ago (96 intervals/day * 7 days)
    df['Usage_kWh_lag1week'] = df['Usage_kWh'].shift(96 * 7)
    
    return df


def create_rolling_features(df):
    """
    Create rolling window features.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe with Usage_kWh column
        
    Returns:
    --------
    pd.DataFrame
        Dataframe with rolling features
    """
    # Rolling mean for 1 hour (4 intervals of 15 minutes), shifted by 1 to avoid data leakage
    df['Usage_mean_1h'] = df['Usage_kWh'].shift(1).rolling(window=4).mean()
    
    return df


def cyclical_encoding(df):
    """
    Apply cyclical encoding to time features.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe with time features
        
    Returns:
    --------
    pd.DataFrame
        Dataframe with cyclical encoded features
    """
    # Cyclical encoding for 'hour'
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    
    # Cyclical encoding for 'day_of_week' (7 days in a week)
    df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    # Cyclical encoding for 'month' (12 months in a year)
    df['month_sin'] = np.sin(2 * np.pi * (df['month'] - 1) / 12)  # month - 1 because months start from 1
    df['month_cos'] = np.cos(2 * np.pi * (df['month'] - 1) / 12)
    
    # Drop original columns that have been encoded
    df.drop(['hour', 'day_of_week', 'month'], axis=1, inplace=True)
    
    return df


def split_train_test(df, train_ratio=0.8):
    """
    Split data into training and testing sets based on time.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    train_ratio : float
        Ratio for training data (default: 0.8)
        
    Returns:
    --------
    tuple
        (X_train, X_test, y_train, y_test)
    """
    # Split based on time
    train_size = int(len(df) * train_ratio)
    train_df, test_df = df[0:train_size], df[train_size:]
    
    # Define features and target
    features = [col for col in df.columns if col != 'Usage_kWh']
    target = 'Usage_kWh'
    
    X_train, y_train = train_df[features], train_df[target]
    X_test, y_test = test_df[features], test_df[target]
    
    return X_train, X_test, y_train, y_test


def scale_features(X_train, X_test):
    """
    Scale numerical features using StandardScaler.
    
    Parameters:
    -----------
    X_train : pd.DataFrame
        Training features
    X_test : pd.DataFrame
        Testing features
        
    Returns:
    --------
    tuple
        (X_train_scaled, X_test_scaled, scaler)
    """
    # Identify numerical features
    numerical_features = X_train.select_dtypes(include=np.number).columns.tolist()
    
    # Initialize StandardScaler
    scaler = StandardScaler()
    
    # Fit scaler ONLY on training data and transform training data
    X_train_scaled = scaler.fit_transform(X_train[numerical_features])
    
    # Transform test data using the SAME scaler
    X_test_scaled = scaler.transform(X_test[numerical_features])
    
    # Convert back to DataFrame
    X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=numerical_features, index=X_train.index)
    X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=numerical_features, index=X_test.index)
    
    return X_train_scaled_df, X_test_scaled_df, scaler


def preprocess_steel_data(input_file_path, output_file_path):
    """
    Complete preprocessing pipeline for steel industry data.
    
    Parameters:
    -----------
    input_file_path : str
        Path to the input CSV file
    output_file_path : str
        Path to save the preprocessed CSV file
        
    Returns:
    --------
    tuple
        (X_train, X_test, y_train, y_test, scaler)
    """
    print("Starting steel industry data preprocessing...")
    
    # Step 1: Load data
    print("1. Loading data...")
    df = load_data(input_file_path)
    print(f"   Original data shape: {df.shape}")
    
    # Step 2: Extract time features
    print("2. Extracting time features...")
    df = extract_time_features(df)
    
    # Step 3: Create lag features
    print("3. Creating lag features...")
    df = create_lag_features(df)
    
    # Step 4: Create rolling features
    print("4. Creating rolling window features...")
    df = create_rolling_features(df)
    
    # Step 5: Handle missing values
    print("5. Handling missing values...")
    print(f"   Missing values before: {df.isnull().sum().sum()}")
    df.dropna(inplace=True)
    print(f"   Data shape after dropping NaN: {df.shape}")
    
    # Step 6: Apply cyclical encoding
    print("6. Applying cyclical encoding...")
    df = cyclical_encoding(df)
    
    # Step 7: Split into train/test
    print("7. Splitting train/test data...")
    X_train, X_test, y_train, y_test = split_train_test(df)
    print(f"   Training set shape: {X_train.shape}")
    print(f"   Testing set shape: {X_test.shape}")
    
    # Step 8: Scale features
    print("8. Scaling features...")
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    
    # Step 9: Save preprocessed data
    print("9. Saving preprocessed data...")
    
    # Combine scaled features with target for saving
    train_combined = X_train_scaled.copy()
    train_combined['Usage_kWh'] = y_train
    
    test_combined = X_test_scaled.copy()
    test_combined['Usage_kWh'] = y_test
    
    # Combine train and test for final output
    final_df = pd.concat([train_combined, test_combined]).sort_index()
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_file_path), exist_ok=True)
    
    # Save to CSV
    final_df.to_csv(output_file_path, index=True)
    print(f"   Preprocessed data saved to: {output_file_path}")
    print(f"   Final preprocessed data shape: {final_df.shape}")
    
    print("Preprocessing completed successfully!")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def main():
    """
    Main function to run the preprocessing pipeline.
    """
    # Define file paths (using relative paths for cross-platform compatibility)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    input_file = os.path.join(project_root, "raw_dataset", "Steel_industry_data.csv")
    output_file = os.path.join(project_root, "raw_dataset", "steel_preprocessed.csv")
    
    # Run preprocessing
    X_train, X_test, y_train, y_test, scaler = preprocess_steel_data(input_file, output_file)
    
    # Print summary
    print("\n" + "="*50)
    print("PREPROCESSING SUMMARY")
    print("="*50)
    print(f"Training features shape: {X_train.shape}")
    print(f"Testing features shape: {X_test.shape}")
    print(f"Training target shape: {y_train.shape}")
    print(f"Testing target shape: {y_test.shape}")
    print(f"Features: {list(X_train.columns)}")
    print("="*50)
    
    return X_train, X_test, y_train, y_test, scaler


if __name__ == "__main__":
    main()
