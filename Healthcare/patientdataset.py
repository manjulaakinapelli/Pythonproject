import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
df=pd.read_csv('patient_dataset.csv')
#print(df)
df.head()
df.shape
df.info()
df.describe(include='all')
print(df.isna().sum())
num_cols = [
    'age', 'blood_pressure', 'cholesterol', 'max_heart_rate',
    'plasma_glucose', 'skin_thickness', 'insulin', 'bmi'
]
for col in num_cols:
    df[col].fillna(df[col].median(), inplace=True)
cat_mode_cols = [
    'chest_pain_type', 'exercise_angina', 'diabetes_pedigree',
    'hypertension', 'heart_disease'
]

for col in cat_mode_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)
df.columns=df.columns.str.capitalize()
df['Gender']=df['Gender'].astype('str').str.strip().str.capitalize()
df['Gender'].fillna('Unknown', inplace=True)
df['Gender'].replace({'1.0':'Male','0.0':'Female'},inplace=True)
df['Residence_type'].fillna(df['Residence_type'].mode()[0], inplace=True)
df['Smoking_status'].fillna('Unknown', inplace=True)
print(df.isnull().sum())
df['Exercise_angina']=df['Exercise_angina'].astype('str').str.strip().str.capitalize()
df['Exercise_angina'].replace({ '1':'Yes','0':'No' },inplace=True)

df['Hypertension']=df['Hypertension'].astype('str').str.strip().str.capitalize()
df['Hypertension'].replace({ '1':'Yes','0':'No' },inplace=True)

df['Heart_disease']=df['Heart_disease'].astype('str').str.strip().str.capitalize()
df['Heart_disease'].replace({ '1':'Yes','0':'No' },inplace=True)

print(df.dtypes)
df['Age_Group'] = pd.cut(
    df['Age'],
    bins=[0, 18, 35, 50, 65, 120],
    labels=['Child', 'Young Adult', 'Adult', 'Middle Age', 'Senior'])
df['Bmi_Category'] = pd.cut(
    df['Bmi'],
    bins=[0, 18.5, 24.9, 29.9, 100],
    labels=['Underweight', 'Normal', 'Overweight', 'Obese']
)
def Blood_pressure(val):
    if val <= 90:
        return 'Low'
    elif val <= 140:
        return 'Normal'
    elif val <= 200:
        return 'Pre-Hypertension'
    else:
        return 'High'
df['Bp_Category'] = df['Blood_pressure'].apply(Blood_pressure)
df['Cholesterol_Level'] = pd.cut(
    df['Cholesterol'],
    bins=[0, 200, 239, 600],
    labels=['Normal', 'Borderline High', 'High']
)
df['Heart_rate_status'] = np.where(
    df['Max_heart_rate'] < 100, 'Low',
    np.where(df['Max_heart_rate'] <= 160, 'Normal', 'High')
)
df['Lifestyle_risk'] = (
    (df['Smoking_status'] != 'Never').astype(int) +
    (df['Bmi'] >= 30).astype(int) +
    (df['Exercise_angina'] == 'Yes').astype(int)
)
df['Metabolic_risk'] = np.where(
    (df['Plasma_glucose'] > 125) | (df['Diabetes_pedigree'] == 1),
    1, 0
)
df['Cardiac_risk_score'] = (
    (df['Age'] > 50).astype(int) +
    (df['Cholesterol'] > 240).astype(int) +
    (df['Blood_pressure'] > 140).astype(int) +
    (df['Smoking_status'] != 'Never').astype(int) +
    (df['Heart_disease'] == 'Yes').astype(int)
)
df['High_risk_patient'] = np.where(
    df['Cardiac_risk_score'] >= 3, 'Yes', 'No'
)
df['Urban_flag'] = np.where(df['Residence_type'] == 'Urban', 1, 0)
df['Gender']=df['Gender'].astype('str').str.strip().str.capitalize()
df.to_csv("cleaned_health_dataset.csv", index=False)

#Age distribution

plt.hist(df['Age'], bins=15)
plt.title('Age Distribution')
plt.xlabel('Age')
plt.ylabel('Number of Patients')
plt.show()


#Gender distribution

df['Gender'].value_counts().plot(kind='bar')
plt.title('Gender Distribution')
plt.xlabel('Gender')
plt.ylabel('Count')
plt.show()

#Smoking status distribution

df['Smoking_status'].value_counts().plot(kind='bar')
plt.title('Smoking Status')
plt.xlabel('Smoking Status')
plt.ylabel('Patients')
plt.show()

#BMI Category vs Cardiac Risk

pd.crosstab(df['Bmi_Category'], df['High_risk_patient']).plot(kind='bar')
plt.title('BMI Category vs Cardiac Risk')
plt.xlabel('BMI Category')
plt.ylabel('Number of Patients')
plt.legend(title='High Risk')
plt.show()

#Age group distribution

df['Age_Group'].value_counts().plot(kind='pie', autopct='%1.1f%%')
plt.title('Age group ditribution')
plt.ylabel('')
plt.show()


#Blood Pressure category

df['Bp_Category'].value_counts().plot(kind='bar')
plt.title('Blood Pressure Levels')
plt.xlabel('BP Category')
plt.ylabel('Patients')
plt.show()


#Lifestyle Risk vs Cardiac Risk Score

pd.crosstab(df['Lifestyle_risk'], df['Cardiac_risk_score']).plot(kind='bar')
plt.title('Lifestyle Risk vs Cardiac Risk Score')
plt.xlabel('Lifestyle Risk Score')
plt.ylabel('Patients')
plt.show()

#Age vs Cardiac Risk

df.boxplot(column='Age', by='High_risk_patient')
plt.title('Age vs Cardiac Risk')
plt.suptitle('')
plt.xlabel('High Risk Patient')
plt.ylabel('Age')
plt.show()

#BMI Distribution (High vs Low Risk)

df[df['High_risk_patient']=='Yes']['Bmi'].plot(kind='hist', bins=15, alpha=0.6)
df[df['High_risk_patient']=='No']['Bmi'].plot(kind='hist', bins=15, alpha=0.6)
plt.title('BMI Distribution by Cardiac Risk')
plt.xlabel('BMI')
plt.ylabel('Patients')
plt.legend(['High Risk','Low Risk'])
plt.show()

#High Risk vs Low Risk

df['High_risk_patient'].value_counts().plot(kind='pie', autopct='%1.1f%%')
plt.title('High Risk vs Low Risk Patients')
plt.ylabel('')
plt.show()

#Smoking Status vs Cardiac Risk

pd.crosstab(df['Smoking_status'], df['High_risk_patient']).plot(kind='bar', stacked=True)
plt.title('Smoking Status vs Cardiac Risk')
plt.xlabel('Smoking Status')
plt.ylabel('Patients')
plt.show()



#BMI vs Cholesterol (Cardiac Risk

risk_color = df['High_risk_patient'].map({'Yes':1,'No':0})
plt.scatter(df['Bmi'], df['Cholesterol'], c=risk_color)
plt.title('BMI vs Cholesterol (Cardiac Risk)')
plt.xlabel('BMI')
plt.ylabel('Cholesterol')
plt.show()

#Blood Pressure vs Cardiac Risk

pd.crosstab(df['Bp_Category'], df['High_risk_patient']).plot(kind='barh')
plt.title('Blood Pressure vs Cardiac Risk')
plt.xlabel('Patients')
plt.ylabel('BP Category')
plt.show()


#Exercise Angina vs Cardiac Risk

pd.crosstab(df['Exercise_angina'], df['High_risk_patient']).plot(kind='bar')
plt.title('Exercise Angina vs Cardiac Risk')
plt.xlabel('Exercise Angina')
plt.ylabel('Patients')
plt.show()


#BMI vs High Risk Patient

sns.violinplot(x='High_risk_patient', y='Bmi', data=df)
plt.title('BMI Distribution by Cardiac Risk')
plt.show()


#Avg Cardiac Risk Score by Age Group

sns.lineplot(
    x='Age_Group',
    y='Cardiac_risk_score',
    data=df,
    estimator='mean',
    marker='o'
)
plt.title('Average Cardiac Risk Score by Age Group')
plt.show()

#Heatmap

corr = df[['Age','Bmi','Cholesterol','Blood_pressure','Cardiac_risk_score']].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()

#Cardiac Risk by Age Group & BMI Category

fig = px.treemap(
    df,
    path=['Age_Group', 'Bmi_Category'],
    values='Cardiac_risk_score',
    color='Cardiac_risk_score',
    color_continuous_scale='Reds',
    title='Cardiac Risk Distribution by Age Group and BMI Category'
)
fig.show()

#BMI vs Cholesterol (Colored by Risk)

fig = px.scatter(
    df,
    x='Bmi',
    y='Cholesterol',
    color='High_risk_patient',
    size='Cardiac_risk_score',
    hover_data=['Age', 'Gender'],
    title='BMI vs Cholesterol by Cardiac Risk'
)
fig.show()