import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier


data = pd.DataFrame({
    "student_id": [1, 2, 3, 4, 5],
    "attendance": [80, 50, 60, 30, 90],
    "marks_trend": [5, -15, 0, -20, 10],
    "fee_delay": [0, 2, 1, 3, 0],
    "assignments_submitted": [8, 3, 6, 2, 9],
    "dropout": [0, 1, 0, 1, 0]
})


X = data.drop(["student_id", "dropout"], axis=1)
y = data["dropout"]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = GradientBoostingClassifier()
model.fit(X_train, y_train)


probabilities = model.predict_proba(X)
risk_scores = probabilities[:, 1]

data["risk_score"] = risk_scores


def get_recommendation(row):
    suggestions = []

    if row["attendance"] < 60:
        suggestions.append("Improve attendance")

    if row["marks_trend"] < -10:
        suggestions.append("Give academic support")

    if row["fee_delay"] > 1:
        suggestions.append("Provide financial help")

    if row["assignments_submitted"] < 5:
        suggestions.append("Monitor assignments")

    return ", ".join(suggestions) if suggestions else "No immediate action needed"


data["recommendation"] = data.apply(get_recommendation, axis=1)


sorted_data = data.sort_values(by="risk_score", ascending=False)

print("\n--- ⚠️ At-Risk Students ---")
print(sorted_data)


print("\n--- 🔍 Check Student Risk ---")

try:
    student_id_input = int(input("Enter Student ID to check: "))

    student = data[data["student_id"] == student_id_input]

    if not student.empty:
        risk_val = student["risk_score"].values[0]
        rec_val = student["recommendation"].values[0]

        print(f"Risk Score: {risk_val:.2f}")
        print(f"Recommendation: {rec_val}")
    else:
        print("Error: Student not found")

except ValueError:
    print("Invalid input! Please enter a number")


data["retained"] = [1, 0, 1, 0, 1] 

print("\n--- 📉 Success Rate ---")
success = data["retained"].mean()
print(f"Retention Rate: {success:.2%}")