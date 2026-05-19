import pandas as pd
xls = pd.ExcelFile(r"C:\Users\HomePC\Documents\Hypertension Cardiology Center Dataset\Hypertension_Cardiology_Center_Dataset.xlsx")
df = xls.parse(xls.sheet_names[1])
df.head()
#print(df)
df['BP_Failure'] = df['BP_Controlled_After_3_Months'].apply(lambda x: 1 if x == 'No' else 0)
#print(df[['BP_Controlled_After_3_Months', 'BP_Failure']])
df['Systolic_Reduction'] = df['Baseline_Systolic_BP'] - df['Followup_Systolic_BP']
df['Diastolic_Reduction'] = df['Baseline_Diastolic_BP'] - df['Followup_Diastolic_BP']

#print(df[['Baseline_Systolic_BP', 'Followup_Systolic_BP', 'Systolic_Reduction']])
#print(df[['Baseline_Diastolic_BP', 'Followup_Diastolic_BP', 'Diastolic_Reduction']])
#df['Medication_Adherence'] = df['Medication_Adherence_Score'].apply(lambda x: 'High' if x >= 8 else ('Medium' if x >= 5 else 'Low'))
#print(df[['Medication_Adherence_Score', 'Medication_Adherence']])

df.groupby('Diabetes_Mellitus')['BP Failure'].mean()
df.groupby('Medication_Adherence')['BP Failure'].mean()
df.groupby('Antihypertensive_Class')['BP_Controlled_Num'].mean()

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Remove identifiers and post-treatment columns before encoding
# This prevents data leakage from patient IDs or follow-up outcome features.
df = df.drop(columns=['Patient_ID', 'Registration_Date'], errors='ignore')
df_encoded = pd.get_dummies(df, drop_first=True)

exclude = [
    'BP Failure',
    'BP_Failure',
    'BP_Controlled_After_3_Months',
    'BP_Controlled_After_3_Months_Yes',
    'BP_Controlled_Num',
    'Systolic Reduction',
    'Systolic_Reduction',
    'Diastolic Reduction',
    'Diastolic_Reduction',
    'Followup_Systolic_BP',
    'Followup_Diastolic_BP',
]
X = df_encoded.drop(columns=exclude, errors='ignore')
y = df_encoded['BP_Failure']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model = LogisticRegression(max_iter=2000)
model.fit(X_train, y_train)

# Feature importance
importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.coef_[0]
}).sort_values(by='Importance', ascending=False)
print(importance)

# Model accuracy and classification report
from sklearn.metrics import accuracy_score, classification_report

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))