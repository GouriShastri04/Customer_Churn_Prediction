import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE 

#PAGE CONFIG
st.set_page_config(
    page_title="Customer Churn Prediction",
    layout="wide"
)

st.title("Customer Churn Prediction & Model Analysis")
st.markdown("Enter the customer details below to predict if they will churn.")
st.markdown("---")

#LOAD AND CLEAN DATA
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("telco.csv") 
    except FileNotFoundError:
        st.error("Error: 'telco.csv' not found. Please place the file in the same directory as this script.")
        st.stop()
        
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_') 
    
    df['total_charges'] = pd.to_numeric(df['total_charges'], errors='coerce')
    df.dropna(subset=['total_charges'], inplace=True) 

    if 'tenure' in df.columns:
        df.rename(columns={'tenure': 'tenure_in_months'}, inplace=True)
    
    return df

df = load_data()

if 'customer_id' in df.columns:
    df = df.drop(columns=['customer_id'])

target_column = [col for col in df.columns if 'churn' in col][0]

#PREPARE FEATURES
X = df.drop(target_column, axis=1)
y = df[target_column]

categorical_features = X.select_dtypes(include='object').columns
numerical_features = X.select_dtypes(include=['int64', 'float64']).columns

encoders = {}
for col in categorical_features:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    encoders[col] = le
    
#Encode the target variable
le_y = LabelEncoder()
y = le_y.fit_transform(y)
encoders[target_column] = le_y 

#TRAIN MODEL WITH SMOTE
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=42)
feature_columns = X_train.columns.tolist()

model = RandomForestClassifier(n_estimators=200, max_depth=3, min_samples_leaf=5, random_state=42)
model.fit(X_train, y_train)

#PREDICTION FUNCTION 
def make_prediction(input_data):
    input_df = pd.DataFrame([input_data])
    
    input_df['seniorcitizen'] = input_df['seniorcitizen'].astype(int)

    for col in feature_columns:
        if col not in input_df.columns:
            input_df[col] = 0 if col in numerical_features else ""

    input_df = input_df[feature_columns]

    for col in categorical_features:
        le = encoders[col]
        if col in input_df.columns:
            input_df[col] = input_df[col].apply(lambda x: x if x in le.classes_ else le.classes_[0])
            input_df[col] = le.transform(input_df[col])

    prediction = model.predict(input_df)
    
    prediction_label = encoders[target_column].inverse_transform(prediction)[0]
    
    if 'Yes' in encoders[target_column].classes_:
        positive_class_index = list(encoders[target_column].classes_).index('Yes')
    elif 'Churn' in encoders[target_column].classes_: # Fallback for 'Churn' if 'Yes' is not used
        positive_class_index = list(encoders[target_column].classes_).index('Churn') 
    else:
        positive_class_index = 1 
        
    prediction_proba = model.predict_proba(input_df)[0][positive_class_index]
    
    return prediction_label, prediction_proba

#SIDEBAR INPUT
st.sidebar.header("Customer Details")
gender = st.sidebar.selectbox('Gender', ('Male', 'Female'))
senior_citizen = st.sidebar.selectbox('Senior Citizen', ('No', 'Yes'))
partner = st.sidebar.selectbox('Partner', ('Yes', 'No'))
dependents = st.sidebar.selectbox('Dependents', ('No', 'Yes'))
tenure = st.sidebar.slider('Tenure (months)', 0, 72, 24) 
phone_service = st.sidebar.selectbox('Phone Service', ('Yes', 'No'))
multiple_lines = st.sidebar.selectbox('Multiple Lines', ('No phone service', 'Yes', 'No'))
internet_service = st.sidebar.selectbox('Internet Service', ('Fiber optic', 'DSL', 'No'))
online_security = st.sidebar.selectbox('Online Security', ('No internet service', 'Yes', 'No'))
online_backup = st.sidebar.selectbox('Online Backup', ('No internet service', 'Yes', 'No'))
device_protection = st.sidebar.selectbox('Device Protection', ('No internet service', 'Yes', 'No'))
tech_support = st.sidebar.selectbox('Tech Support', ('No internet service', 'Yes', 'No'))
streaming_tv = st.sidebar.selectbox('Streaming TV', ('No internet service', 'Yes', 'No'))
streaming_movies = st.sidebar.selectbox('Streaming Movies', ('No internet service', 'Yes', 'No'))
contract = st.sidebar.selectbox('Contract', ('Month-to-month', 'One year', 'Two year'))
paperless_billing = st.sidebar.selectbox('Paperless Billing', ('Yes', 'No'))
payment_method = st.sidebar.selectbox('Payment Method', ('Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'))
monthly_charges = st.sidebar.slider('Monthly Charges ($)', 0.0, 120.0, 75.0)
total_charges = st.sidebar.slider('Total Charges ($)', 0.0, 9000.0, 2500.0)

#CORRECTED INPUT DICTIONARY
input_data = {
    'gender': gender,
    'seniorcitizen': 1 if senior_citizen == 'Yes' else 0,
    'partner': partner,
    'dependents': dependents,
    'tenure_in_months': tenure, 
    'phone_service': phone_service,
    'multiple_lines': multiple_lines,
    'internet_service': internet_service,
    'online_security': online_security,
    'online_backup': online_backup,
    'device_protection': device_protection,
    'tech_support': tech_support,
    'streaming_tv': streaming_tv,
    'streaming_movies': streaming_movies,
    'contract': contract,
    'paperless_billing': paperless_billing,
    'payment_method': payment_method,
    'monthly_charge': monthly_charges,
    'total_charges': total_charges
}

#PREDICTION AND GRAPHS
if st.button('Predict Churn', type="primary"):
    prediction, probability = make_prediction(input_data)
    
    st.markdown("---")
    
    is_churn = prediction.lower() in ['yes', 'churn']

    if is_churn:
        st.error(f"### Prediction: **{prediction}**")
        st.warning(f"Probability of Churn: **{probability:.2f}**")
        st.warning("This customer is likely to churn. Take action!")
    else:
        st.success(f"### Prediction: **{prediction}**")
        st.info(f"Probability of Churn: **{probability:.2f}**")
        st.info("This customer is likely to stay.")

    #DYNAMIC GRAPHS
    
    # 1. Prediction probability
    with st.expander("Churn Probability"):
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        no_churn_prob = 1 - probability
        
        ax1.bar(['No Churn', 'Churn'], [no_churn_prob, probability], 
                color=['#3F88C5' if not is_churn else '#D3D3D3', '#F55353' if is_churn else '#D3D3D3'])
        
        # Highlight the predicted class
        ax1.text(0, no_churn_prob + 0.01, f"{no_churn_prob:.2f}", ha='center', color='black', 
                 weight='bold' if not is_churn else 'normal')
        ax1.text(1, probability + 0.01, f"{probability:.2f}", ha='center', color='black', 
                 weight='bold' if is_churn else 'normal')

        ax1.set_title("Customer Churn Probability Distribution")
        ax1.set_ylim(0, 1.1)
        st.pyplot(fig1)

    # 2. Feature importance (top 10) - STATIC
    with st.expander("Top 10 Feature Importance"):
        st.caption("This graph shows the most influential features for the overall model.")
        fi = pd.Series(model.feature_importances_, index=feature_columns).sort_values(ascending=True)
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        fi[-10:].plot(kind='barh', ax=ax2, color='coral')
        ax2.set_title("Top 10 Feature Importance")
        ax2.set_xlabel("Importance Score")
        st.pyplot(fig2)

    # 3. Confusion matrix - STATIC
    with st.expander("Confusion Matrix (Test Data)"):
        st.caption("This shows how well the model performed on the test data.")
        y_pred = model.predict(X_test)
        
        labels = encoders[target_column].classes_
        cm = confusion_matrix(y_test, y_pred)
        
        fig3, ax3 = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax3, xticklabels=labels, yticklabels=labels)
        ax3.set_xlabel("Predicted")
        ax3.set_ylabel("Actual")
        ax3.set_title("Confusion Matrix")
        st.pyplot(fig3)

    # 4. Customer vs Average Tenure - DYNAMIC (FIXED)
    with st.expander("Customer vs Average Tenure"):
        mean_tenure = df['tenure_in_months'].mean()
        
        fig4, ax4 = plt.subplots(figsize=(6, 4))
        ax4.bar(['Customer Tenure', 'Average Tenure'],
                [input_data['tenure_in_months'], mean_tenure], 
                color=['#FFA07A', '#1E90FF'])
        ax4.set_ylabel("Tenure (months)")
        ax4.set_ylim(0, max(input_data['tenure_in_months'], mean_tenure) * 1.2)
        ax4.set_title("Customer Tenure Compared to Dataset Average")
        
        for i, val in enumerate([input_data['tenure_in_months'], mean_tenure]):
            ax4.text(i, val + 0.5, f"{val:.1f}", ha='center')
        st.pyplot(fig4)

#MODEL PERFORMANCE
#st.markdown("---")
#st.subheader("Overall Model Accuracy (on Balanced Test Data)")
#y_pred = model.predict(X_test)
#accuracy = accuracy_score(y_test, y_pred)
#st.write(f"Accuracy on test data: **{accuracy:.2f}**")

#python -m streamlit run churn.py
