
# In[3]
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("Libraries loaded successfully!")

# In[5]
# Make sure 'LLCP2023.XPT' is in the exact same folder as this notebook
filename = 'LLCP2023.XPT'

print("Loading raw data... please wait.")
# We use 'utf-8' encoding to handle text correctly
df_raw = pd.read_sas(filename, encoding='utf-8')

print(f"Data Loaded! Total Rows: {df_raw.shape[0]}")
print(f"Total Columns: {df_raw.shape[1]}")

# In[7]
# --- CELL 3: Select & Rename Columns (VERIFIED against your 2023 Codebook) ---

# Mapping 2023 Variable Names -> Readable Names
column_map = {
    'DIABETE4': 'Diabetes_012', # Target Variable
    '_RFHYPE6': 'HighBP',       # High Blood Pressure
    'TOLDHI3': 'HighChol',      # High Cholesterol
    '_CHOLCH3': 'CholCheck',    # Cholesterol check in past 5 years
    '_BMI5': 'BMI',             # Body Mass Index
    'SMOKE100': 'Smoker',       # Smoked 100 cigarettes in lifetime
    'CVDSTRK3': 'Stroke',       # Ever diagnosed with a stroke
    '_MICHD': 'HeartDiseaseorAttack', # Heart disease/attack
    '_TOTINDA': 'PhysActivity', # Physical activity in past 30 days
    '_RFDRHV8': 'HvyAlcoholConsump', # Heavy drinker (Note: Ends in 8 for 2023)
    '_HLTHPL1': 'AnyHealthcare', # Health insurance coverage
    'MEDCOST1': 'NoDocbcCost',  # Could not see doc due to cost
    'GENHLTH': 'GenHlth',       # General Health rating
    'MENTHLTH': 'MentHlth',     # Days mental health not good
    'PHYSHLTH': 'PhysHlth',     # Days physical health not good
    'DIFFWALK': 'DiffWalk',     # Difficulty walking
    '_SEX': 'Sex',              # Sex
    '_AGEG5YR': 'Age',          # Age category
    'EDUCA': 'Education',       # Education level
    'INCOME3': 'Income'         # Income level
}

# Note: 'Fruits' and 'Veggies' were removed as they are not in the 2023 Core Section.

# Filter the dataframe
# We check if keys exist first to prevent errors
existing_cols = [col for col in column_map.keys() if col in df_raw.columns]
df = df_raw[existing_cols].copy()

# Rename them
df.rename(columns=column_map, inplace=True)

print(f"Success! Reduced columns to {df.shape[1]}.")
print("Here are your cleaned columns:")
print(df.columns.tolist())
print(df.head())

# In[8]
# --- CELL 4: Data Cleaning & Logic ---

print(f"Starting cleaning on {len(df)} rows...")

# 1. Drop Missing Values (NaN)
df.dropna(inplace=True)

# 2. Clean Target: Diabetes_012
# Raw 2023 Codes: 1=Yes, 2=Gestational, 3=No, 4=Pre-diabetes
# We drop 2 (Gestational) and 7/9 (Refused)
df = df[df['Diabetes_012'].isin([1, 3, 4])]
# Map to: 0=No, 1=Pre, 2=Yes
df['Diabetes_012'] = df['Diabetes_012'].replace({3:0, 1:2, 4:1})

# 3. Clean Standard Binary Variables (1=Yes, 2=No)
# We want to convert this to: 1=Yes, 0=No
vars_yes_no = [
    'HighChol', 'CholCheck', 'Smoker', 'Stroke', 'HeartDiseaseorAttack', 
    'PhysActivity', 'AnyHealthcare', 'NoDocbcCost', 'DiffWalk', 'Sex' 
]
# Note: For Sex, 1=Male, 2=Female -> Becomes 1=Male, 0=Female

for col in vars_yes_no:
    # Keep only 1 and 2 (Remove 7=Don't Know, 9=Refused)
    df = df[df[col].isin([1, 2])]
    # Change 2 to 0
    df[col] = df[col].replace({2: 0})

# 4. Clean "Inverted" Binary Variables (1=No, 2=Yes)
# Some calculated variables use 1 for No. We want 0 for No.
# Codes: 1=No, 2=Yes, 9=Refused/Missing
vars_no_yes = ['HighBP', 'HvyAlcoholConsump']

for col in vars_no_yes:
    df = df[df[col].isin([1, 2])]
    # Change 1 (No) to 0, 2 (Yes) to 1
    df[col] = df[col].replace({1: 0, 2: 1})

# 5. Clean Income (1-11)
# Remove 77 (Don't Know) and 99 (Refused)
df = df[df['Income'] <= 11]

# 6. Clean Mental/Physical Health (0-30 days)
# 88 = None (0 days). 77/99 = Refused.
df['MentHlth'] = df['MentHlth'].replace({88: 0})
df['PhysHlth'] = df['PhysHlth'].replace({88: 0})
# Keep only valid range 0-30
df = df[df['MentHlth'] <= 30]
df = df[df['PhysHlth'] <= 30]

# 7. Clean BMI
# CDC stores BMI as integer (e.g. 2550 = 25.50). We divide by 100.
df['BMI'] = df['BMI'] / 100

print("Cleaning Complete!")
print(f"Final Row Count: {len(df)}")
print("First 5 rows of clean data:")
print(df.head())

# In[9]
# --- CELL 5: Export to CSV ---

# Save to your folder
filename = 'Diabetes_2023_Cleaned.csv'
df.to_csv(filename, index=False)

print(f"Success! Your clean dataset is saved as: {filename}")
print("You can now upload this file to RapidMiner or Power BI.")
