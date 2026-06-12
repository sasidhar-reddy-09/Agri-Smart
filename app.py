import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(page_title="AgriSmart", page_icon="🌾", layout="wide")

FEATURES = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
CROP_EMOJI = {
    'rice':'🌾','maize':'🌽','chickpea':'🫘','kidneybeans':'🫘','pigeonpeas':'🌿',
    'mothbeans':'🌿','mungbean':'🌿','blackgram':'🌿','lentil':'🫘',
    'pomegranate':'🍎','banana':'🍌','mango':'🥭','grapes':'🍇',
    'watermelon':'🍉','muskmelon':'🍈','apple':'🍎','orange':'🍊',
    'papaya':'🍈','coconut':'🥥','cotton':'🌱','jute':'🌿','coffee':'☕',
}

@st.cache_resource
def load_model():
    return joblib.load('models/trained_model.pkl')

@st.cache_data
def load_data():
    return pd.read_csv('dataset/Crop_recommendation.csv')

# ── Sidebar ────────────────────────────────────────────────────────────────
st.sidebar.title("🌾 AgriSmart")
page = st.sidebar.radio("Navigate", ["🏠 Recommend Crop", "📊 Data Insights", "🤖 Model Performance"])

try:
    bundle = load_model()
    model, scaler, le = bundle['model'], bundle['scaler'], bundle['encoder']
    all_results = bundle.get('all_results', {})
except FileNotFoundError:
    st.error("Model not found. Run `python generate_dataset.py` then `python train_model.py` first.")
    st.stop()

df = load_data()

# ══════════════════════════════════════════════════════════════════════════
# PAGE 1 – Recommend Crop
# ══════════════════════════════════════════════════════════════════════════
if page == "🏠 Recommend Crop":
    st.title("🌾 AgriSmart – Crop Recommendation System")
    st.markdown("Enter your soil and environmental conditions to get the best crop recommendation.")

    col1, col2 = st.columns(2)
    with col1:
        N    = st.slider("Nitrogen (N)",        0,   200, 80)
        P    = st.slider("Phosphorus (P)",       0,   200, 40)
        K    = st.slider("Potassium (K)",        0,   200, 40)
        temp = st.slider("Temperature (°C)",     0.0, 50.0, 25.0, 0.1)
    with col2:
        hum  = st.slider("Humidity (%)",         0.0, 100.0, 70.0, 0.1)
        ph   = st.slider("Soil pH",              0.0, 14.0,  6.5,  0.1)
        rain = st.slider("Rainfall (mm)",        0.0, 400.0, 100.0, 0.5)

    if st.button("🔍 Recommend Crop", use_container_width=True, type="primary"):
        X_input = scaler.transform([[N, P, K, temp, hum, ph, rain]])
        pred_idx  = model.predict(X_input)[0]
        crop_name = le.inverse_transform([pred_idx])[0]
        proba     = model.predict_proba(X_input)[0]
        confidence = proba[pred_idx] * 100
        emoji = CROP_EMOJI.get(crop_name, "🌱")

        st.success(f"### {emoji} Recommended Crop: **{crop_name.title()}**")
        st.metric("Confidence Score", f"{confidence:.1f}%")

        # Top 3 alternatives
        top3_idx = np.argsort(proba)[::-1][:3]
        st.markdown("**Top 3 Predictions:**")
        for i, idx in enumerate(top3_idx):
            name = le.inverse_transform([idx])[0]
            e    = CROP_EMOJI.get(name, "🌱")
            st.progress(int(proba[idx]*100), text=f"{i+1}. {e} {name.title()} — {proba[idx]*100:.1f}%")

# ══════════════════════════════════════════════════════════════════════════
# PAGE 2 – Data Insights
# ══════════════════════════════════════════════════════════════════════════
elif page == "📊 Data Insights":
    st.title("📊 Dataset Insights")

    st.subheader("Dataset Overview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Records", len(df))
    col2.metric("Number of Crops", df['label'].nunique())
    col3.metric("Features", len(FEATURES))
    st.dataframe(df.describe().round(2), use_container_width=True)

    # Crop distribution
    st.subheader("Crop Distribution")
    fig, ax = plt.subplots(figsize=(12, 4))
    counts = df['label'].value_counts()
    ax.bar(counts.index, counts.values, color=sns.color_palette("viridis", len(counts)))
    ax.set_xticklabels(counts.index, rotation=45, ha='right')
    ax.set_ylabel("Count")
    st.pyplot(fig)
    plt.close()

    # Correlation heatmap
    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(df[FEATURES].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    st.pyplot(fig)
    plt.close()

    # Feature distributions
    st.subheader("Feature Distributions")
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    axes = axes.flatten()
    for i, feat in enumerate(FEATURES):
        axes[i].hist(df[feat], bins=30, color='steelblue', edgecolor='white')
        axes[i].set_title(feat)
    axes[-1].axis('off')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Temperature & Rainfall by crop
    st.subheader("Temperature & Rainfall by Crop")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    crop_means = df.groupby('label')[['temperature', 'rainfall']].mean().sort_values('temperature')
    ax1.barh(crop_means.index, crop_means['temperature'], color='tomato')
    ax1.set_xlabel("Avg Temperature (°C)")
    ax2.barh(crop_means.index, crop_means['rainfall'], color='steelblue')
    ax2.set_xlabel("Avg Rainfall (mm)")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ══════════════════════════════════════════════════════════════════════════
# PAGE 3 – Model Performance
# ══════════════════════════════════════════════════════════════════════════
elif page == "🤖 Model Performance":
    st.title("🤖 Model Performance")

    # Model accuracy comparison
    if all_results:
        st.subheader("Model Accuracy Comparison")
        fig, ax = plt.subplots(figsize=(8, 4))
        names  = list(all_results.keys())
        scores = list(all_results.values())
        colors = ['gold' if s == max(scores) else 'steelblue' for s in scores]
        ax.barh(names, scores, color=colors)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Accuracy")
        for i, v in enumerate(scores):
            ax.text(v + 0.005, i, f"{v:.4f}", va='center')
        st.pyplot(fig)
        plt.close()

        best = max(all_results, key=all_results.get)
        st.success(f"✅ Best Model: **{best}** with accuracy **{all_results[best]:.4f}**")

    # Classification report on test set
    st.subheader("Classification Report (Best Model)")
    X = df[FEATURES].values
    y = le.transform(df['label'])
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_test_s = scaler.transform(X_test)
    y_pred   = model.predict(X_test_s)

    report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report).T.round(3)
    st.dataframe(report_df, use_container_width=True)

    # Confusion matrix
    st.subheader("Confusion Matrix")
    cm  = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=le.classes_, yticklabels=le.classes_, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Feature importance (if tree-based)
    if hasattr(model, 'feature_importances_'):
        st.subheader("Feature Importance")
        imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
        fig, ax = plt.subplots(figsize=(7, 4))
        imp.plot(kind='barh', color='seagreen', ax=ax)
        ax.set_xlabel("Importance")
        st.pyplot(fig)
        plt.close()
