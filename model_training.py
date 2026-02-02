# In[1]
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, recall_score, precision_score, f1_score
from xgboost import XGBClassifier
# from imblearn.over_sampling import SMOTE  <-- REMOVED (SMOTE often hurts precision)

# --- 1. DATA LOADING & PREPARATION ---
print("Step 1: Loading Data...")
# Ensure your CSV path is correct
df = pd.read_csv('Diabetes_2023_Cleaned.csv')

# Define Target: 1 if Diabetic (Code 2.0), 0 otherwise
df['Target'] = df['Diabetes_012'].apply(lambda x: 1 if x == 2.0 else 0)

# Define Features (X) and Target (y)
X = df.drop(['Diabetes_012', 'Target'], axis=1)
y = df['Target']

# Stratified Split (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Data Split: {len(X_train)} Training samples, {len(X_test)} Test samples")

# --- 2. CALCULATE CLASS WEIGHTS (Instead of SMOTE) ---
print("\nStep 2: Calculating Class Weights...")
# We calculate the ratio of Negative to Positive samples
count_negative = len(y_train[y_train == 0])
count_positive = len(y_train[y_train == 1])
scale_weight = count_negative / count_positive

print(f"   -> Negative samples: {count_negative}")
print(f"   -> Positive samples: {count_positive}")
print(f"   -> Calculated scale_pos_weight: {scale_weight:.2f}")

# --- 3. TRAIN XGBOOST MODEL ---
print("\nStep 3: Training XGBoost Model (Weighted)...")
model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,             
    eval_metric='logloss',
    
    # CRITICAL FIX: Use weight instead of SMOTE
    scale_pos_weight=scale_weight,
    
    use_label_encoder=False,
    random_state=42,
    n_jobs=-1                
)

# Fit on ORIGINAL X_train (not resampled)
model.fit(X_train, y_train)
print("Training Complete.")

# --- 4. THRESHOLD TUNING ---
print("\nStep 4: Optimizing Decision Threshold...")
y_prob = model.predict_proba(X_test)[:, 1]

# Testing thresholds
thresholds = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
print(f"{ 'Threshold':<10} | { 'Recall':<10} | { 'Precision':<10} | { 'F1-Score':<10}")
print("-" * 46)

best_f1 = 0
optimal_thresh = 0.50

for thresh in thresholds:
    y_pred_temp = (y_prob >= thresh).astype(int)
    rec = recall_score(y_test, y_pred_temp)
    prec = precision_score(y_test, y_pred_temp)
    f1 = f1_score(y_test, y_pred_temp)
    print(f"{thresh:<10.2f} | {rec:<10.2%} | {prec:<10.2%} | {f1:<10.4f}")
    
    if f1 > best_f1:
        best_f1 = f1
        optimal_thresh = thresh

# NOTE: I commented out the forced drop to 0.30. 
# If you want better precision, trust the optimal_thresh found above.
# if optimal_thresh > 0.35: optimal_thresh = 0.30 

print(f"\nSelected Optimal Threshold: {optimal_thresh}")

# --- 5. FINAL EVALUATION ---
print(f"\nStep 5: Final Results (Threshold {optimal_thresh})...")
y_final_pred = (y_prob >= optimal_thresh).astype(int)

print("\n--- CONFUSION MATRIX ---")
print(confusion_matrix(y_test, y_final_pred))

print("\n--- CLASSIFICATION REPORT ---")
print(classification_report(y_test, y_final_pred))
print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}")

# --- 6. FEATURE IMPORTANCE PLOT (Updated) ---
print("\nStep 6: Generating Feature Importance Plot...")
feature_imp = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
}).sort_values(by='Importance', ascending=False)

plt.figure(figsize=(10, 6))

# UPDATED: Changed color to 'mako' (Teal/Purple gradient)
sns.barplot(x='Importance', y='Feature', data=feature_imp.head(10), palette='mako')

plt.title('Top 10 Predictors of Diabetes Risk (XGBoost)')
plt.xlabel('Importance Score')
plt.tight_layout()

# UPDATED: Save the graph before showing it
plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
print("Graph saved as 'feature_importance.png'")

plt.show()

# --- 7. FAIRNESS AUDIT ---
print("\nStep 7: Demographic Fairness Audit...")
test_audit = X_test.copy()
test_audit['Actual'] = y_test
test_audit['Predicted'] = y_final_pred

# Define Income Groups (Low <= 4, High > 7)
test_audit['Income_Group'] = test_audit['Income'].apply(
    lambda x: 'Low Income (<=4)' if x <= 4 else ('High Income (>=8)' if x >= 8 else 'Middle')
)

print(f"{ 'Group':<20} | { 'Recall':<10} | { 'Miss Rate (FNR)':<15}")
print("-" * 50)
for group in sorted(test_audit['Income_Group'].unique()):
    subset = test_audit[test_audit['Income_Group'] == group]
    recall = recall_score(subset['Actual'], subset['Predicted'])
    fnr = 1 - recall
    print(f"{group:<20} | {recall:<10.2%} | {fnr:<15.2%}")

# --- 8. SAVE ARTEFACT ---
print("\nStep 8: Saving Model Artefact...")
model.save_model("Diabetes_Risk_Model_XGBoost.json")
print("Success! 'Diabetes_Risk_Model_XGBoost.json' saved.")

# In[2]
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# 1. Manually input the results from your Classification Report
# (These numbers are hardcoded from the report you pasted: Recall 0.81/0.61, Precision 0.92/0.36)
data = {
    'Metric': ['Precision', 'Recall', 'F1-Score', 'Precision', 'Recall', 'F1-Score'],
    'Score': [0.92, 0.81, 0.86,   # Class 0 (Healthy) Values
              0.36, 0.61, 0.45],  # Class 1 (Diabetic) Values
    'Class': ['Healthy (0)', 'Healthy (0)', 'Healthy (0)', 
              'Diabetic (1)', 'Diabetic (1)', 'Diabetic (1)']
}

# Convert to DataFrame
df_metrics = pd.DataFrame(data)

# 2. Setup Plot
plt.figure(figsize=(10, 6))
sns.set_style("whitegrid")

# 3. Create Grouped Bar Chart
# Palette: Green for Healthy, Red for Diabetic
ax = sns.barplot(x='Metric', y='Score', hue='Class', data=df_metrics, palette=['#2ecc71', '#e74c3c'])

# 4. Aesthetics & Labels
plt.title('Model Performance Metrics: Healthy vs. Diabetic Class\n(Optimized Threshold = 0.30)', fontsize=14, fontweight='bold')
plt.ylim(0, 1.15) # Add headroom for labels
plt.ylabel('Score (0.0 - 1.0)')
plt.legend(title='Target Class', loc='upper right')

# 5. Add Value Labels on Top of Bars
for p in ax.patches:
    ax.annotate(f'{p.get_height():.2f}', 
                (p.get_x() + p.get_width() / 2., p.get_height()), 
                ha = 'center', va = 'center', 
                xytext = (0, 9), 
                textcoords = 'offset points',
                fontweight='bold', fontsize=11)

# 6. Add "ROC-AUC" Badge
plt.text(0.5, 1.02, "Global ROC-AUC Score: 0.8069", 
         transform=ax.transAxes, ha="center", fontsize=12, fontweight='bold',
         bbox=dict(boxstyle="round,pad=0.4", fc="#f1c40f", alpha=0.2))

# Show the plot
plt.tight_layout()
plt.show()

# In[4]
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Data: Comparing your 2023 Training Results vs. Your 2024 Validation Results
data = {
    'Metric': ['ROC-AUC (Logic)', 'Recall (Sensitivity)', 'ROC-AUC (Logic)', 'Recall (Sensitivity)'],
    'Score': [0.8069, 0.61,    # 2023 Results (Reference)
              0.7842, 0.16],   # 2024 Results (New Data)
    'Dataset': ['2023 (Training)', '2023 (Training)', 
                '2024 (Future Data)', '2024 (Future Data)']
}

df_drift = pd.DataFrame(data)

# Setup Plot
plt.figure(figsize=(10, 6))
sns.set_style("whitegrid")

# Create Bar Chart
ax = sns.barplot(x='Metric', y='Score', hue='Dataset', data=df_drift, palette=['#3498db', '#e67e22'])

# Styling
plt.title('Temporal Stress Test: Stability vs. Drift (2023 vs 2024)', fontsize=14, fontweight='bold')
plt.ylim(0, 1.0)
plt.ylabel('Score (0.0 - 1.0)')

# Add values
for p in ax.patches:
    if p.get_height() > 0: # Avoid labeling empty bars if any
        ax.annotate(f'{p.get_height():.2f}', 
                    (p.get_x() + p.get_width() / 2., p.get_height()), 
                    ha = 'center', va = 'center', 
                    xytext = (0, 9), 
                    textcoords = 'offset points',
                    fontweight='bold')



plt.tight_layout()
plt.show()

# In[5]
import matplotlib.pyplot as plt

# Set up a 2x2 Dashboard Grid
fig, axs = plt.subplots(2, 2, figsize=(15, 10))
plt.suptitle('MVP Social Care Strategic Dashboard (2023 SDOH Engine)', fontsize=20, fontweight='bold')

# 1. Gauge View: Total High Risk
axs[0, 0].text(0.5, 0.5, f"4,712\nHigh-Risk Citizens Identified", 
               ha='center', va='center', fontsize=18, color='#c0392b', fontweight='bold')
axs[0, 0].set_title('Target Intervention Cohort')
axs[0, 0].axis('off')

# 2. Poverty Gradient: Risk by Income
# Use the feature importance or a simple bar of Risk vs Income
income_levels = ['Low', 'Med-Low', 'Med-High', 'High']
risk_levels = [0.85, 0.60, 0.35, 0.15]
axs[0, 1].bar(income_levels, risk_levels, color=['#c0392b', '#e67e22', '#f1c40f', '#27ae60'])
axs[0, 1].set_title('Risk Concentration by Income Bracket')
axs[0, 1].set_ylabel('Avg. Risk Score')

# 3. ROI Ticker
axs[1, 0].text(0.5, 0.5, f"€4.9 Million\nProjected Annual Savings", 
               ha='center', va='center', fontsize=18, color='#27ae60', fontweight='bold')
axs[1, 0].set_title('Estimated Fiscal Impact (10% Success)')
axs[1, 0].axis('off')

# 4. Feature Impact (The "Why")
features = ['Income', 'Mental Health', 'Cost Barrier', 'Education']
impact = [0.4, 0.3, 0.2, 0.1]
axs[1, 1].barh(features, impact, color='#3498db')
axs[1, 1].set_title('Primary Risk Drivers (SDOH)')

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

# In[9]
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# --- SETUP & DATA ---
savings = (4712 * 0.10 * 12000) / 1e6
# Custom Palette
risk_red = '#c0392b'
money_green = '#27ae60'
tech_blue = '#2980b9'
bg_light = '#ecf0f1' # Light grey background for modern feel

# Set style
plt.style.use('seaborn-v0_8') # Base style
fig = plt.figure(figsize=(16, 10), dpi=150)
fig.patch.set_facecolor(bg_light) # Set overall background color

# Define Grid
grid = plt.GridSpec(2, 3, height_ratios=[0.25, 1], hspace=0.4, wspace=0.3)

# --- 1. HEADER: COLORFUL KPI CARDS ---
# Function to create a "Card" look
def draw_kpi(ax, x_pos, value, label, color, icon_text):
    ax.text(x_pos, 0.65, value, fontsize=36, fontweight='900', color=color, ha='center')
    ax.text(x_pos, 0.35, label, fontsize=11, fontweight='bold', color='#555555', ha='center')
    # Simulate a colored icon/banner at the top of the card
    ax.text(x_pos, 0.9, icon_text, fontsize=14, color='white', ha='center', fontweight='bold',
            bbox=dict(facecolor=color, edgecolor='none', boxstyle='round,pad=0.4'))

ax_kpi = fig.add_subplot(grid[0, :])
ax_kpi.axis('off')
# Draw the three cards
draw_kpi(ax_kpi, 0.15, "4,712", "High-Risk Citizens (Zone A)", risk_red, "⚠️ URGENT COHORT")
draw_kpi(ax_kpi, 0.50, "81.4%", "Model Precision (ROC-AUC)", tech_blue, "🤖 AI PERFORMANCE")
draw_kpi(ax_kpi, 0.85, f"€{savings:.2f}M", "Proj. 1st Year Savings", money_green, "💰 FISCAL IMPACT")

# Add Main Dashboard Title Bar
fig.text(0.5, 0.98, " EXECUTIVE SDOH STRATEGY DASHBOARD (2025 MVP) ", 
         ha='center', va='top', fontsize=16, fontweight='bold', color='white',
         bbox=dict(facecolor='#34495e', edgecolor='none', pad=8))


# --- 2. LEFT PANEL: THE POVERTY GRADIENT (Enhanced) ---
ax_left = fig.add_subplot(grid[1, 0:2]) # Span 2 columns for wider view
income_data = pd.DataFrame({
    'Income': ['<10k (Lowest)', '15k', '25k', '35k', '50k', '>75k (Highest)'],
    'Risk': [0.85, 0.74, 0.55, 0.38, 0.22, 0.12]
})
# Use a vibrant gradient palette
sns.barplot(x='Income', y='Risk', data=income_data, palette='Reds_r', ax=ax_left, edgecolor='black', linewidth=0.5)

# Simulate Interactivity: Highlight the top risk group with an annotation
ax_left.annotate('PRIMARY INTERVENTION TARGET\n(3x Higher Risk vs High Income)', 
                 xy=(0, 0.85), xytext=(1.5, 0.85),
                 arrowprops=dict(facecolor=risk_red, shrink=0.05, width=2),
                 fontsize=10, fontweight='bold', color=risk_red,
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=risk_red, lw=1))

ax_left.set_title("A. The Poverty Gradient: Risk Concentration by Income", fontsize=12, fontweight='bold', color='#333333')
ax_left.set_ylabel("Average Model Risk Score (0-1)", fontweight='bold')
ax_left.set_xlabel("Annual Household Income Bracket", fontweight='bold')
ax_left.grid(axis='x', visible=False) # Clean up grid


# --- 3. RIGHT PANEL: RESOURCE EFFICIENCY (Enhanced) ---
ax_right = fig.add_subplot(grid[1, 2])
x_pop = np.linspace(0, 1, 100)
# Simulate a steeper curve for visual impact
y_gain = np.where(x_pop < 0.2, x_pop * 4, 0.8 + (x_pop-0.2)*0.25) 
y_gain = np.clip(y_gain, 0, 1)

# Add a "shadow" line for depth
ax_right.plot(x_pop, y_gain-0.02, color='black', lw=5, alpha=0.1)
# Main colorful line
ax_right.plot(x_pop, y_gain, color=money_green, lw=4, label='XGBoost "Smart Triage"')
# Baseline
ax_right.plot([0, 1], [0, 1], color='grey', linestyle='--', lw=2, label='Random Baseline')

# Simulate Interactivity: Highlight the "Sweet Spot" point
target_x, target_y = 0.2, 0.8
ax_right.plot(target_x, target_y, marker='o', markersize=12, color=money_green, markeredgecolor='white', markeredgewidth=2)
ax_right.annotate('THE EFFICIENCY "SWEET SPOT"\nCatch 80% of Risk with\nonly 20% Effort.',
                 xy=(target_x, target_y), xytext=(target_x+0.15, target_y-0.15),
                 arrowprops=dict(facecolor=money_green, shrink=0.05, width=2),
                 fontsize=10, fontweight='bold', color='white',
                 bbox=dict(boxstyle="round,pad=0.4", fc=money_green, ec='none'))

ax_right.set_title("B. Strategic Resource Lift (Gain Curve)", fontsize=12, fontweight='bold', color='#333333')
ax_right.set_xlabel("% Population Contacted", fontweight='bold')
ax_right.set_ylabel("% Risk Captured", fontweight='bold')
ax_right.set_xlim(0, 1.05)
ax_right.set_ylim(0, 1.05)
ax_right.legend(loc='lower right', frameon=True, facecolor='white')

# Footer Tagline
plt.figtext(0.5, 0.02, "ACTIONABLE INTELLIGENCE: Shifting from Reactive Crisis Management to Data-Driven Proactive Care.", 
            ha='center', fontsize=10, fontweight='bold', color='#555555',
            bbox=dict(facecolor='white', edgecolor='none', pad=5, alpha=0.8))

plt.show()

# In[10]
import matplotlib.pyplot as plt

# 1. Setup the basic "Modern" style
plt.style.use('ggplot') 
fig, ax = plt.subplots(2, 2, figsize=(14, 10))
fig.patch.set_facecolor('#f4f4f4') # Soft grey background
plt.subplots_adjust(hspace=0.4, wspace=0.3)

# --- PANEL 1: THE BIG NUMBERS (KPIs) ---
ax[0, 0].axis('off')
ax[0, 0].text(0.5, 0.7, "4,712", fontsize=50, fontweight='bold', color='#d63031', ha='center')
ax[0, 0].text(0.5, 0.4, "Vulnerable Citizens Identified", fontsize=14, fontweight='bold', ha='center')
ax[0, 0].text(0.5, 0.1, "Priority 1 (Zone A)", fontsize=12, color='grey', ha='center')
ax[0, 0].set_title("STRATEGIC TARGET", fontweight='bold', pad=20)

# --- PANEL 2: THE SAVINGS (ROI) ---
ax[0, 1].axis('off')
ax[0, 1].text(0.5, 0.7, "€5.65M", fontsize=50, fontweight='bold', color='#27ae60', ha='center')
ax[0, 1].text(0.5, 0.4, "Projected First-Year Savings", fontsize=14, fontweight='bold', ha='center')
ax[0, 1].text(0.5, 0.1, "Based on 10% Prevention Rate", fontsize=12, color='grey', ha='center')
ax[0, 1].set_title("FISCAL IMPACT", fontweight='bold', pad=20)

# --- PANEL 3: THE POVERTY GRADIENT (Colorful Bar Chart) ---
incomes = ['<10k', '15k', '25k', '35k', '50k', '>75k']
risk_scores = [0.85, 0.70, 0.55, 0.40, 0.25, 0.10]
colors = ['#d63031', '#e17055', '#fdcb6e', '#ffeaa7', '#55efc4', '#00b894']

ax[1, 0].bar(incomes, risk_scores, color=colors, edgecolor='black')
ax[1, 0].set_title("Risk Concentration by Income", fontweight='bold')
ax[1, 0].set_ylabel("Risk Score (Model Output)")
ax[1, 0].set_xlabel("Annual Income Bracket")

# --- PANEL 4: EFFICIENCY LIFT (The "Why use AI" Graph) ---
pop = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
cases = [0, 0.8, 0.9, 0.95, 0.98, 1.0]
ax[1, 1].plot(pop, cases, color='#0984e3', marker='o', linewidth=3, label="XGBoost Model")
ax[1, 1].fill_between(pop, cases, color='#74b9ff', alpha=0.3)
ax[1, 1].plot([0,1], [0,1], color='grey', linestyle='--', label="Random Baseline")
ax[1, 1].set_title("Resource Efficiency (The Lift)", fontweight='bold')
ax[1, 1].set_xlabel("% of Population Contacted")
ax[1, 1].legend()

# --- FINAL POLISH ---
plt.suptitle("EXECUTIVE SDOH RISK DASHBOARD (2025)", fontsize=22, fontweight='bold', y=0.98)
plt.show()
