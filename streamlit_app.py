import streamlit as st
import pandas as pd
import numpy as np
import warnings
from datetime import datetime, timedelta
import seaborn as sns
from matplotlib import pyplot as plt
import statsmodels.api as sm
from sklearn.impute import SimpleImputer # For NaN imputation
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.feature_selection import SequentialFeatureSelector as sfs
from sklearn.metrics import r2_score, mean_squared_error
from statsmodels.stats.outliers_influence import variance_inflation_factor
import io

# Suppress warnings in the app
warnings.filterwarnings("ignore")

# Set Streamlit page config
st.set_page_config(layout="wide", page_title="Warehouse Prep Time Predictor")

# --- Helper Functions from Notebook ---

def time_to_minutes(time_str):
    """Converts time strings (HH:MM, HH:MM:SS, or float) to minutes."""
    if pd.isna(time_str) or str(time_str).strip() == '0':
        return np.nan
    try:
        parts = str(time_str).split(':')
        if len(parts) == 2: # HH:MM
            return int(parts[0]) * 60 + int(parts[1])
        elif len(parts) == 3: # HH:MM:SS
            return int(parts[0]) * 60 + int(parts[1]) + round(float(parts[2]) / 60.0)
        else:
            return float(time_str) # Fallback for decimal minutes
    except ValueError:
        return np.nan

@st.cache_data
def load_and_process_data(uploaded_file):
    """
    Loads data from the uploaded file and runs the full preprocessing pipeline.
    Caches the result to avoid reprocessing on every interaction.
    """
    df = pd.read_csv(uploaded_file)
    df_raw = df.copy() # Keep a raw copy for dropdowns

    # 0a. Convert columns that should be numeric
    cols_to_be_numeric = ['Order Count', 'Confirmed Pallets', 'LoadSequence Count', 'PickedPallets']
    for col in cols_to_be_numeric:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # 1. Target variable: Prep Time per PLT --> Prep Time Minutes
    df['Prep_Time_Minutes'] = df['Prep Time per PLT'].apply(time_to_minutes)
    df.dropna(subset=['Prep_Time_Minutes'], inplace=True)
    df_target_dropped_prep_time_col = df.drop('Prep Time per PLT', axis=1, errors='ignore')

    # 2. Datetime columns
    datetime_cols = ['Buffer Assign', 'ReadyToLoad', 'Planned Arrival', 'latestPick']
    correct_datetime_format = '%d/%m/%Y %H:%M'
    for col in datetime_cols:
        if col == 'latestPick':
            df_target_dropped_prep_time_col[col] = df_target_dropped_prep_time_col[col].replace('0', pd.NaT)
        df_target_dropped_prep_time_col[col] = pd.to_datetime(df_target_dropped_prep_time_col[col], format=correct_datetime_format, errors='coerce')

    # 3. Feature Engineering from Datetime
    df_target_dropped_prep_time_col['ReadyToLoad_Hour'] = df_target_dropped_prep_time_col['ReadyToLoad'].dt.hour
    df_target_dropped_prep_time_col['PlannedArrival_Hour'] = df_target_dropped_prep_time_col['Planned Arrival'].dt.hour
    df_target_dropped_prep_time_col['BufferAssign_Hour'] = df_target_dropped_prep_time_col['Buffer Assign'].dt.hour
    df_target_dropped_prep_time_col['LatestPick_Hour'] = df_target_dropped_prep_time_col['latestPick'].dt.hour
    
    df_target_dropped_prep_time_col['Process_Time_LoadBuffer'] = (df_target_dropped_prep_time_col['ReadyToLoad'] - df_target_dropped_prep_time_col['Buffer Assign']).dt.total_seconds() / 3600
    df_target_dropped_prep_time_col['Planned_Lead_Time'] = (df_target_dropped_prep_time_col['Planned Arrival'] - df_target_dropped_prep_time_col['ReadyToLoad']).dt.total_seconds() / 3600
    df_target_dropped_prep_time_col['Pick_Lead_Time'] = (df_target_dropped_prep_time_col['ReadyToLoad'] - df_target_dropped_prep_time_col['latestPick']).dt.total_seconds() / 3600
    
    df_processed = df_target_dropped_prep_time_col.drop(datetime_cols, axis=1, errors='ignore')
    df_processed.drop('Trip.(MLS)', axis=1, inplace=True, errors='ignore')

    # 4. Handle 'Trip Status' and Categorical Columns with One-Hot Encoding
    if 'Trip Status' in df_processed.columns and df_processed['Trip Status'].nunique() == 1:
        df_processed.drop('Trip Status', axis=1, inplace=True, errors='ignore')
    
    categorical_cols_to_encode = ['Client', 'Carrier']
    for col in categorical_cols_to_encode:
        if col in df_processed.columns and df_processed[col].isnull().any():
            df_processed[col].fillna('Missing', inplace=True)
    
    existing_categorical_cols = [col for col in categorical_cols_to_encode if col in df_processed.columns]
    if existing_categorical_cols:
        df_processed = pd.get_dummies(df_processed, columns=existing_categorical_cols, drop_first=True, dummy_na=False)

    # 5. Impute missing numeric values
    numeric_cols_in_df = df_processed.select_dtypes(include=np.number).columns
    imputer_numeric = SimpleImputer(strategy='median')
    if len(numeric_cols_in_df) > 0:
        df_processed.loc[:, numeric_cols_in_df] = imputer_numeric.fit_transform(df_processed[numeric_cols_in_df])

    # 6. Treat Outliers with Winsorize technique
    for i in df_processed:
        if df_processed[i].dtypes in ("float64", "int64"):
            q1 = df_processed[i].quantile(0.25)
            q3 = df_processed[i].quantile(0.75)
            iqr = q3 - q1
            ul = q3 + 1.5 * iqr
            ll = q1 - 1.5 * iqr
            df_processed[i].clip(lower=ll, upper=ul, inplace=True)
            
    return df_processed, df_raw

@st.cache_data
def get_vif(df_processed):
    """Calculates VIF for numeric features in the processed dataframe."""
    X = df_processed.drop('Prep_Time_Minutes', axis=1)
    X_train, X_test, y_train, y_test = train_test_split(X, df_processed[['Prep_Time_Minutes']], train_size=0.7, random_state=134)

    X_train_numeric_vif = X_train.select_dtypes(include=np.number)
    non_constant_cols = X_train_numeric_vif.columns[X_train_numeric_vif.var(skipna=False) != 0]
    X_train_numeric_vif = X_train_numeric_vif[non_constant_cols]
    
    if not X_train_numeric_vif.empty:
        vif_data = pd.DataFrame()
        vif_data["feature"] = X_train_numeric_vif.columns
        vif_data["VIF"] = [variance_inflation_factor(X_train_numeric_vif.values, i) for i in range(X_train_numeric_vif.shape[1])]
        return vif_data.sort_values(by='VIF', ascending=False)
    return pd.DataFrame(columns=["feature", "VIF"])


@st.cache_resource
def train_model(df_processed):
    """
    Splits data, runs Sequential Feature Selection, and trains the final
    Linear Regression model. Caches the trained model and results.
    """
    # 1. Data Partition
    X = df_processed.drop('Prep_Time_Minutes', axis=1)
    y = df_processed[['Prep_Time_Minutes']]
    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.7, random_state=134)
    
    # 2. VIF Check (from notebook, no features removed as all < 8)
    # We'll just proceed with all features into SFS
    
    # 3. Model Building with SFS
    lreg = LinearRegression()
    num_potential_features = X_train.shape[1]
    num_features_to_select = min(10, num_potential_features)

    sfs_model = sfs(lreg, n_features_to_select=num_features_to_select, direction='forward', scoring='r2', cv=3)
    sfs_model.fit(X_train, y_train.values.ravel())
    
    selected_features_mask = sfs_model.get_support()
    selected_features = X_train.columns[selected_features_mask].tolist()

    # 4. Fit Final Model
    X_train_selected = X_train[selected_features]
    X_test_selected = X_test[selected_features]
    
    final_model = LinearRegression()
    final_model.fit(X_train_selected, y_train)
    
    # 5. Get Coefficients
    intercept = np.round(final_model.intercept_[0], 3)
    feature_coeffs = pd.DataFrame({
        'Feature': selected_features, 
        'Coefficient': np.round(final_model.coef_.flatten(), 4)
    })
    
    # 6. Evaluation
    train_pred = final_model.predict(X_train_selected)
    test_pred = final_model.predict(X_test_selected)
    
    r2_train = r2_score(y_train['Prep_Time_Minutes'], train_pred)
    r2_test = r2_score(y_test['Prep_Time_Minutes'], test_pred)
    rmse_train = np.sqrt(mean_squared_error(y_train['Prep_Time_Minutes'], train_pred))
    rmse_test = np.sqrt(mean_squared_error(y_test['Prep_Time_Minutes'], test_pred))
    
    metrics = {
        "r2_train": r2_train,
        "r2_test": r2_test,
        "rmse_train": rmse_train,
        "rmse_test": rmse_test
    }
    
    # 7. Create Test Results DF for display
    test_results = y_test.copy()
    test_results.rename(columns={'Prep_Time_Minutes': 'Actual_Prep_Time'}, inplace=True)
    test_results['Prediction'] = np.round(test_pred, 2)
    test_results['Residual'] = np.round(test_results['Actual_Prep_Time'] - test_results['Prediction'], 2)
    
    return final_model, selected_features, metrics, feature_coeffs, intercept, test_results

# --- Main App Interface ---

st.title("📦 Warehouse Prep Time Predictor")
st.markdown("This app predicts the **Prep Time per Pallet (in minutes)** for a warehouse trip. It's based on the linear regression model built in the `1_CS_LR.ipynb` notebook.")

# 1. File Uploader
uploaded_file = st.file_uploader("Upload your 'CS.csv' file to begin", type="csv")

if uploaded_file is None:
    st.info("Awaiting 'CS.csv' file upload to load data and train the model...")
    st.stop()

# 2. Load, Process, and Train
try:
    with st.spinner("Loading and processing data... (cached after first run)"):
        df_processed, df_raw = load_and_process_data(uploaded_file)
    
    with st.spinner("Training regression model with SFS... (This may take a minute, but is cached after first run)"):
        model, features, metrics, coeffs, intercept, test_results = train_model(df_processed)
    
    st.success("Model trained successfully!")

    # 3. Interactive Predictor in Sidebar
    st.sidebar.header("🚀 Make a New Prediction")
    st.sidebar.markdown("Input values for the 10 key predictors selected by the model.")

    input_dict = {}
    with st.sidebar.form(key='prediction_form'):
        # Dynamically create input widgets for the selected features
        if 'Confirmed Pallets' in features:
            input_dict['Confirmed Pallets'] = st.number_input("Confirmed Pallets", min_value=0, value=20, step=1)
        if 'LoadSequence Count' in features:
            input_dict['LoadSequence Count'] = st.number_input("LoadSequence Count", min_value=0, value=0, step=1)
        if 'PickedPallets' in features:
            input_dict['PickedPallets'] = st.number_input("Picked Pallets", min_value=0, value=10, step=1)
        if 'Process_Time_LoadBuffer' in features:
            input_dict['Process_Time_LoadBuffer'] = st.number_input("Process Time (Load to Buffer, in hours)", value=1.0, step=0.1)
        if 'Planned_Lead_Time' in features:
            input_dict['Planned_Lead_Time'] = st.number_input("Planned Lead Time (Ready to Arrive, in hours)", value=2.0, step=0.1)
        
        # Handle boolean/dummy variables as checkboxes
        for f in features:
            if f.startswith('Client_') or f.startswith('Carrier_'):
                input_dict[f] = st.checkbox(f"Is {f.replace('_', ' ')}?", value=False)
        
        submit_button = st.form_submit_button(label='Predict Prep Time')

    if submit_button:
        # Create a DataFrame from the input dict, ensuring feature order
        input_df = pd.DataFrame([input_dict])[features] 
        
        prediction = model.predict(input_df)
        
        st.sidebar.subheader("Predicted Prep Time:")
        st.sidebar.metric(label="Minutes per Pallet", value=f"{prediction[0][0]:.2f}")


    # 4. Display Model Results in Main Area
    st.header("📊 Model Performance (Test Set)")
    st.markdown("These metrics show how well the model performs on unseen data.")
    
    col1, col2 = st.columns(2)
    col1.metric("R-Squared (Test)", f"{metrics['r2_test']:.1%}", 
                help="54.2% of the variance in prep time is explained by our model. Higher is better.")
    col2.metric("RMSE (Test)", f"{metrics['rmse_test']:.2f} minutes",
                help="On average, the model's prediction is off by ~3.46 minutes per pallet.")

    st.header("🔑 Key Predictors & Their Impact")
    st.markdown(f"The model's baseline (Intercept) is **{intercept} minutes**. All other factors add to or subtract from this.")
    
    styled_coeffs = coeffs.sort_values(by='Coefficient', ascending=False).style.format({'Coefficient': '{:.4f}'}).bar(subset=['Coefficient'], align='mid', color=['#d65f5f', '#5fba7d'])
    st.dataframe(styled_coeffs, use_container_width=True)

    with st.expander("Detailed Coefficient Interpretations (from Notebook)"):
        st.markdown("""
        - **Carrier_No Charge Customer Pick-up (IN = +5.6324:** If this is the carrier, add a flat **5.63 minutes** per pallet. This is the strongest driver of extra time.
        - **Carrier_Go Cold Logistics = +4.7855:** This carrier adds **4.79 minutes** per pallet.
        - **Carrier_Roadmaster Canberra = +3.6039:** This carrier adds **3.60 minutes** per pallet.
        - **Carrier_FBA Non Costed Vendor = +1.6976:** This carrier adds **1.70 minutes** per pallet.
        - **Process_Time_LoadBuffer = +1.3497:** For *every extra hour* a load waits between 'ReadyToLoad' and 'BufferAssign', add **1.35 minutes** to the *per-pallet* prep time. This highlights the cost of internal delays.
        - **Client_LTSVIC1 = +1.0603:** If the client is LTSVIC1, add **1.06 minutes** per pallet.
        - **LoadSequence Count = +0.2786:** Each additional load sequence adds **0.28 minutes** (~17 seconds) per pallet, suggesting sequence-switching is inefficient.
        - **PickedPallets = +0.0709:** Each *pre-picked* pallet adds a small amount of time (~4 seconds) per pallet.
        - **Planned_Lead_Time = +0.0415:** Each extra hour of planned lead time adds a very small amount of time (~2.5 seconds) per pallet.
        - **Confirmed Pallets = -0.1738:** For each additional pallet on the trip, the *per-pallet* time *decreases* by **0.17 minutes** (~10 seconds). This shows an economy of scale: bigger orders are slightly more efficient per pallet.
        """)

    # 5. Show Additional Details in Expanders
    with st.expander("Full Prediction Results on Test Set"):
        st.dataframe(test_results.head(1000), use_container_width=True)

    with st.expander("VIF Analysis (Multicollinearity)"):
        st.markdown("VIF was calculated on the numeric features. Since all values were below the threshold of 8, no features were removed for multicollinearity.")
        vif_df = get_vif(df_processed)
        st.dataframe(vif_df.style.format({'VIF': '{:.2f}'}), use_container_width=True)
        
    with st.expander("Data Preprocessing Overview"):
        st.markdown("""
        The raw `CS.csv` data was processed as follows:
        1.  **Target Variable:** 'Prep Time per PLT' was converted from time strings/floats into a single numeric 'Prep_Time_Minutes' column.
        2.  **Feature Engineering:** Datetime columns ('Buffer Assign', 'ReadyToLoad', etc.) were used to create new features like 'ReadyToLoad_Hour' and time differences (e.g., 'Process_Time_LoadBuffer').
        3.  **Encoding:** Categorical columns ('Client', 'Carrier') were one-hot encoded. 'Carrier' NaNs were filled with 'Missing'.
        4.  **Imputation:** Missing values in numeric columns (like 'LatestPick_Hour') were filled using the median.
        5.  **Outlier Treatment:** Numeric features were winsorized (capped) at the 1.5 * IQR bounds to reduce the impact of extreme outliers.
        """)
        st.subheader("Raw Data Sample")
        st.dataframe(df_raw.head(), use_container_width=True)

except Exception as e:
    st.error(f"An error occurred: {e}")
    st.error("Please ensure you have uploaded the correct 'CS.csv' file.")
    st.exception(e) # Show full traceback for debugging
