import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

# --- STEP 1: Load and Split the Data (70/30 Stratified) ---
df = pd.read_csv("clinic_appointments.csv")

X = df.drop("no_show", axis=1)
# Encode target: 1 = no-show (positive class / overbook), 0 = checked-in (hold)
y = (df["no_show"] == "no-show").astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

print(f"Train rows: {len(X_train)} | No-show rate: {y_train.mean():.1%}")
print(f"Test rows:  {len(X_test)} | No-show rate: {y_test.mean():.1%}\n")

# --- STEP 2: Fit Decision Tree (v1) ---
# Using max_depth=3 keeps the rules interpretable for clinic staff and prevents overfitting
v1 = DecisionTreeClassifier(max_depth=3, random_state=42)
v1.fit(X_train, y_train)

print("--- Decision Tree Rules ---")
print(export_text(v1, feature_names=list(X.columns)))

# Save a clean tree diagram for your slide
plt.figure(figsize=(14, 7))
plot_tree(
    v1,
    feature_names=list(X.columns),
    class_names=["Hold (Show)", "Overbook (No-Show)"],
    filled=True,
    rounded=True,
    fontsize=10,
)
plt.title("Clinic Overbooking Decision Tree (v1, max_depth=3)")
plt.tight_layout()
plt.savefig("decision_tree_v1.png", dpi=300)

# --- STEP 3: Evaluate Fit (Baseline vs. v1 on Test Set) ---
# Baseline: predict 0 (checked-in / hold) for everyone
y_pred_base = np.zeros_like(y_test)
tn_b, fp_b, fn_b, tp_b = confusion_matrix(y_test, y_pred_base).ravel()

# v1 predictions
y_pred_train = v1.predict(X_train)
y_pred_test = v1.predict(X_test)
tn_v1, fp_v1, fn_v1, tp_v1 = confusion_matrix(y_test, y_pred_test).ravel()

print("--- Evaluation Metrics (Test Set, n=120) ---")
print(
    f"Baseline -> Accuracy: {accuracy_score(y_test, y_pred_base):.1%} | "
    f"TN={tn_b}, FP={fp_b}, FN={fn_b}, TP={tp_b}"
)
print(
    f"v1 Model -> Train Acc: {accuracy_score(y_train, y_pred_train):.1%} | "
    f"Test Acc: {accuracy_score(y_test, y_pred_test):.1%} | "
    f"Precision: {precision_score(y_test, y_pred_test):.1%} | "
    f"Recall: {recall_score(y_test, y_pred_test):.1%} | "
    f"TN={tn_v1}, FP={fp_v1}, FN={fn_v1}, TP={tp_v1}\n"
)


# --- STEP 4: Decision Function & Upcoming Appointments D and E ---
def overbook_decision(appointment_dict, model):
  row = pd.DataFrame([appointment_dict])
  pred = model.predict(row)[0]
  leaf_id = model.apply(row)[0]
  decision = "Overbook" if pred == 1 else "Hold"
  return decision, leaf_id


appt_D = {
    "lead_time_days": 21,
    "prior_no_shows": 1,
    "age": 27,
    "distance_miles": 9.5,
    "sms_reminder": 0,
    "new_patient": 1,
    "appointment_hour": 15,
}
appt_E = {
    "lead_time_days": 3,
    "prior_no_shows": 0,
    "age": 61,
    "distance_miles": 2.0,
    "sms_reminder": 1,
    "new_patient": 0,
    "appointment_hour": 9,
}

dec_D, leaf_D = overbook_decision(appt_D, v1)
dec_E, leaf_E = overbook_decision(appt_E, v1)
print(f"Appointment D -> Leaf #{leaf_D} -> Decision: {dec_D}")
print(f"Appointment E -> Leaf #{leaf_E} -> Decision: {dec_E}\n")

# --- STEP 5: Financial Quantification ---
# Cost matrix: TN=$0, FP=-$60 (overbooked & showed), FN=-$120 (held & no-showed), TP=$0
val_base = (tn_b * 0) + (fp_b * -60) + (fn_b * -120) + (tp_b * 0)
val_v1 = (tn_v1 * 0) + (fp_v1 * -60) + (fn_v1 * -120) + (tp_v1 * 0)

print("--- Financial Impact (Test Set, 120 Appointments) ---")
print(f"Baseline Total: ${val_base:,} (${val_base / len(y_test):.2f} per appointment)")
print(f"v1 Model Total: ${val_v1:,} (${val_v1 / len(y_test):.2f} per appointment)")
print(
    f"Net Savings:    ${val_v1 - val_base:,} (${(val_v1 - val_base) / len(y_test):.2f} per appointment)"
)