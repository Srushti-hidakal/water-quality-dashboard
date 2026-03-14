import pandas as pd
import numpy as np
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
import matplotlib.pyplot as plt

# ------------------------------
# 1. DATA GENERATION + AUGMENTATION
# ------------------------------
def generate_data(n=100):
    data = []
    for _ in range(n):
        quality = np.random.choice(["Good","Medium","Poor"], p=[0.4,0.35,0.25])
        if quality=="Good":
            pH = np.random.uniform(6.5,8.5)
            temp = np.random.uniform(20,27)
            cond = np.random.uniform(50,500)
        elif quality=="Medium":
            pH = np.random.uniform(6,9)
            temp = np.random.uniform(22,30)
            cond = np.random.uniform(400,900)
        else:
            pH = np.random.choice([np.random.uniform(3,6), np.random.uniform(9,12)])
            temp = np.random.uniform(15,35)
            cond = np.random.uniform(900,1500)
        data.append([pH,temp,cond,quality])
    return pd.DataFrame(data, columns=["pH","Temperature","Conductivity","Quality"])

df = generate_data(50)
# Data augmentation
noise = np.random.normal(0,0.2,df[["pH","Temperature","Conductivity"]].shape)
df_aug = df.copy()
df_aug[["pH","Temperature","Conductivity"]] += noise
df = pd.concat([df, df_aug], ignore_index=True)

# ------------------------------
# 2. SPLIT + SCALE
# ------------------------------
X = df[["pH","Temperature","Conductivity"]]
y = df["Quality"]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train,X_test,y_train,y_test = train_test_split(X_scaled, y, test_size=0.25, random_state=42)

# ------------------------------
# 3. ENSEMBLE MODEL
# ------------------------------
knn = KNeighborsClassifier(n_neighbors=3)
rf = RandomForestClassifier(n_estimators=120, random_state=42)
ensemble = VotingClassifier([('knn',knn),('rf',rf)], voting='soft')
ensemble.fit(X_train, y_train)
fitted_rf = ensemble.named_estimators_['rf']
importances = fitted_rf.feature_importances_

# ------------------------------
# 4. STREAMLIT DASHBOARD
# ------------------------------
st.set_page_config(page_title="IoT Water Quality Dashboard", layout="wide")
st.title("💧 IoT-Style Water Quality Dashboard")

# Sidebar input
st.sidebar.header("Input Water Parameters")
pH_val = st.sidebar.slider("pH", 0.0, 14.0, 7.0, 0.1)
temp_val = st.sidebar.slider("Temperature (°C)", 0.0, 50.0, 25.0, 0.1)
cond_val = st.sidebar.slider("Conductivity (µS/cm)", 0.0, 2000.0, 500.0, 1.0)

# Predict button
if st.button("Predict"):
    X_input = scaler.transform([[pH_val, temp_val, cond_val]])
    pred = ensemble.predict(X_input)[0]
    probs = ensemble.predict_proba(X_input)[0]
    class_colors = {'Good':'#2ECC71','Medium':'#F1C40F','Poor':'#E74C3C'}

    # --- Highlight predicted class ---
    st.subheader("Prediction Result")
    st.markdown(f"<div style='background-color:{class_colors[pred]};padding:10px;border-radius:5px;'>"
                f"<h3 style='color:white;text-align:center'>Predicted Water Quality: {pred}</h3></div>",
                unsafe_allow_html=True)

    # --- Display Probabilities as color-coded horizontal bars ---
    st.subheader("Prediction Probabilities")
    prob_df = pd.DataFrame({'Class':['Good','Medium','Poor'],'Probability':probs})
    fig, ax = plt.subplots(figsize=(6,3))
    bars = ax.barh(prob_df['Class'], prob_df['Probability'], color=[class_colors[c] for c in prob_df['Class']])
    ax.set_xlim(0,1)
    ax.set_xlabel("Probability")
    ax.set_title("Class Probabilities")
    for bar, prob in zip(bars, prob_df['Probability']):
        ax.text(prob+0.02, bar.get_y()+0.3, f"{prob:.2f}", va='center')
    st.pyplot(fig)

    # --- Feature Importance Chart ---
    st.subheader("Feature Importance")
    fig2, ax2 = plt.subplots(figsize=(5,3))
    bars2 = ax2.bar(["pH","Temperature","Conductivity"], importances, color=['#3498DB','#9B59B6','#1ABC9C'])
    ax2.set_ylim(0,1)
    ax2.set_ylabel("Importance Score")
    ax2.set_title("Feature Importance (Random Forest)")
    for bar, imp in zip(bars2, importances):
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02, f"{imp:.2f}", ha='center')
    st.pyplot(fig2)

    # --- Dynamic Explanation ---
    st.subheader("Prediction Reasoning")
    explanation = ""
    if pred=="Poor":
        explanation = ("The predicted water quality is **Poor** because:\n"
                       "- pH is outside the Good range (too low or high)\n"
                       "- Temperature is high or outside Good range\n"
                       "- Conductivity is very high, indicating contamination\n"
                       "- Feature importance indicates pH contributes most to this decision")
    elif pred=="Medium":
        explanation = ("Water quality is **Medium** due to moderate deviations in pH, temperature, or conductivity.\n"
                       "- Feature importance shows contribution of each parameter")
    else:
        explanation = ("Water quality is **Good**. All features are in optimal range.\n"
                       "- Feature importance shows contribution of each parameter")
    st.markdown(explanation)

    # --- Recommended Actions ---
    st.subheader("Recommended Actions")
    if pred == "Good":
        st.markdown("✅ Water quality is good. No immediate action needed.")
    elif pred == "Medium":
        st.markdown(
            "- ⚠️ Water is of medium quality. Recommended actions:\n"
            "  - Slightly adjust pH if needed (add lime or neutralizing agents).\n"
            "  - Use basic filtration to reduce contaminants.\n"
            "  - Monitor temperature and avoid prolonged exposure to heat."
        )
    else:  # Poor
        st.markdown(
            "- ❌ Water is poor quality. Immediate action required:\n"
            "  - Use strong filtration or treatment (RO, sediment filters).\n"
            "  - Chemical treatment to adjust pH to safe levels.\n"
            "  - Avoid consumption without purification.\n"
            "  - Regularly monitor conductivity and chemical contaminants."
        )
