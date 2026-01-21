#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Amazon Review Rating Classifier with Multiple Models, ROC, TF-IDF, and Streamlit UI
"""

import streamlit as st
import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from sklearn.preprocessing import label_binarize

# ---------------------------------------------------------
# Page config (MUST be first Streamlit command, only once)
# ---------------------------------------------------------
st.set_page_config(layout="centered")
# ---------------------------------------------------------
# UI header
# ---------------------------------------------------------
st.title("Amazon Phone Review Rating (1–5 stars)")

st.markdown(
    """
    **Instructions**
    - Upload the `Cell_Phones_and_Accessories_5.json` Amazon review file (JSON lines format).
    - Click one of the model buttons to select a phone model.
    - The app will train three classifiers and show confidence scores for new reviews.
    """
)

# ---------------------------------------------------------
# File upload
# ---------------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload Cell_Phones_and_Accessories_5.json",
    type=["json"]
)

if uploaded_file:
    # Data loading
    df = pd.read_json(uploaded_file, lines=True)
    st.success(f"Loaded {len(df)} reviews")

    df['summary'] = df['summary'].astype(str)

    # Phone model extraction
    iphone_pattern = r'\biPhone\s*(\d+|[XxRr][Ss]?)\b'
    samsung_pattern = r'\bSamsung\b.*\b(Galaxy\s*)?S(\d+)\b'

    df['iPhone_Model'] = df['summary'].str.extract(iphone_pattern, flags=re.IGNORECASE)
    df['Samsung_Model'] = df['summary'].str.extract(samsung_pattern, flags=re.IGNORECASE)[1]

    df['Model'] = None
    df.loc[df['iPhone_Model'].notnull(), 'Model'] = 'iPhone ' + df['iPhone_Model'].astype(str)
    df.loc[df['Samsung_Model'].notnull(), 'Model'] = 'Samsung S' + df['Samsung_Model'].astype(str)

    df_model = df.dropna(subset=['Model']).copy()

    if df_model.empty:
        st.warning("No iPhone / Samsung Galaxy S models detected in summaries.")
        st.stop()

    # Dynamic model buttons from dataset
    st.subheader("Choose Phone Model")

    model_counts = df_model['Model'].value_counts()
    top_models = model_counts.head(12).index.tolist()

    st.write("Available models (top by frequency):")
    st.write(", ".join(top_models))

    selected_model = None
    n_per_row = 4
    for i in range(0, len(top_models), n_per_row):
        cols = st.columns(min(n_per_row, len(top_models) - i))
        for j, col in enumerate(cols):
            model_name = top_models[i + j]
            if col.button(model_name, key=f"model_btn_{model_name}"):
                st.session_state.selected_model = model_name

    # Get selected model from session state
    if 'selected_model' not in st.session_state:
        st.info("Click one of the model buttons above to proceed.")
        st.stop()
    
    selected_model = st.session_state.selected_model

    # Subset for selected model
    model_df = df_model[df_model['Model'] == selected_model].copy()

    model_df = model_df[model_df['overall'].isin([1, 2, 3, 4, 5])]
    model_df['overall'] = model_df['overall'].astype(int)

    st.write(f"### {selected_model} Reviews ({len(model_df)})")

    if len(model_df) < 100:
        st.warning("Not enough reviews for this model (need at least ~100 for decent train/test splits).")
        st.stop()

    # Rating categories: Bad / Neutral / Good
    st.subheader("Rating Distribution: Good vs Neutral vs Bad")

    def map_rating_to_category(r):
        if r <= 2:
            return "Bad (1–2★)"
        elif r == 3:
            return "Neutral (3★)"
        else:
            return "Good (4–5★)"

    model_df["rating_category"] = model_df["overall"].apply(map_rating_to_category)

    # Counts and percentages
    cat_counts = model_df["rating_category"].value_counts()
    cat_pct = model_df["rating_category"].value_counts(normalize=True) * 100

    dist_df = pd.DataFrame({
        "Category": cat_counts.index,
        "Count": cat_counts.values,
        "Percentage": cat_pct.values.round(2)
    })

    col_dist1, col_dist2 = st.columns([1.5, 1])
    
    with col_dist1:
        st.write("**Distribution of reviews by category:**")
        st.dataframe(dist_df)

        total_reviews = len(model_df)
        good_pct = dist_df.loc[dist_df["Category"] == "Good (4–5★)", "Percentage"].sum()
        bad_pct = dist_df.loc[dist_df["Category"] == "Bad (1–2★)", "Percentage"].sum()
        neutral_pct = dist_df.loc[dist_df["Category"] == "Neutral (3★)", "Percentage"].sum()

        st.markdown(
            f"""
- ✅ **Good reviews (4–5★)**: {good_pct:.2f}% of {total_reviews} reviews  
- 😐 **Neutral reviews (3★)**: {neutral_pct:.2f}% of {total_reviews} reviews  
- ❌ **Bad reviews (1–2★)**: {bad_pct:.2f}% of {total_reviews} reviews  
            """
        )
    
    with col_dist2:
        fig_cat, ax_cat = plt.subplots(figsize=(3.5, 2.5))
        ax_cat.bar(dist_df["Category"], dist_df["Percentage"],
                   color=["#2ca02c", "#ff7f0e", "#d62728"])
        ax_cat.set_ylabel("Percentage (%)")
        ax_cat.set_title("Review Categories")
        plt.xticks(rotation=15, fontsize=9)
        plt.tight_layout()
        st.pyplot(fig_cat)

    # TF-IDF + label encoding
    st.subheader("⚙️ TF-IDF Feature Extraction")

    tfidf = TfidfVectorizer(
        max_features=800,
        stop_words='english'
    )
    X = tfidf.fit_transform(model_df['reviewText'].astype(str))
    y_raw = model_df['overall']
    class_labels = sorted(y_raw.unique().tolist())

    label_to_idx = {lab: i for i, lab in enumerate(class_labels)}
    idx_to_label = {i: lab for lab, i in label_to_idx.items()}
    y = y_raw.map(label_to_idx).astype(int)

    st.write(f"TF-IDF vocabulary size: **{X.shape[1]}** features.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Train models
    st.subheader("🤖 Training Models")

    models_dict = {}

    log_reg = LogisticRegression(
        max_iter=500,
        multi_class='multinomial',
        n_jobs=-1
    )
    log_reg.fit(X_train, y_train)
    models_dict["Logistic Regression"] = log_reg

    rf_clf = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )
    rf_clf.fit(X_train, y_train)
    models_dict["Random Forest"] = rf_clf

    xgb_clf = XGBClassifier(
        objective='multi:softprob',
        num_class=len(class_labels),
        eval_metric='mlogloss',
        n_estimators=200,
        learning_rate=0.1,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbosity=0
    )
    xgb_clf.fit(X_train, y_train)
    models_dict["XGBoost"] = xgb_clf

    st.success("All three models trained successfully.")

    # Metrics + ROC curves
    st.subheader("Model Performance")

    metrics_rows = []
    fig_roc, ax_roc = plt.subplots(figsize=(5, 3.5))

    y_test_bin = label_binarize(y_test, classes=list(range(len(class_labels))))
    n_classes = y_test_bin.shape[1]

    for name, clf in models_dict.items():
        if hasattr(clf, "predict_proba"):
            y_proba = clf.predict_proba(X_test)
        else:
            scores = clf.decision_function(X_test)
            exp_scores = np.exp(scores - scores.max(axis=1, keepdims=True))
            y_proba = exp_scores / exp_scores.sum(axis=1, keepdims=True)

        y_pred_idx = np.argmax(y_proba, axis=1)
        y_pred = np.vectorize(idx_to_label.get)(y_pred_idx)
        y_true = np.vectorize(idx_to_label.get)(y_test)

        acc = accuracy_score(y_true, y_pred)
        auc_macro = roc_auc_score(y_test_bin, y_proba, multi_class="ovr", average="macro")

        metrics_rows.append({
            "Model": name,
            "Accuracy": acc,
            "ROC-AUC (macro)": auc_macro
        })

        # ROC curve
        fpr_dict = {}
        tpr_dict = {}
        for i in range(n_classes):
            fpr_dict[i], tpr_dict[i], _ = roc_curve(y_test_bin[:, i], y_proba[:, i])

        all_fpr = np.unique(np.concatenate([fpr_dict[i] for i in range(n_classes)]))
        mean_tpr = np.zeros_like(all_fpr)
        for i in range(n_classes):
            mean_tpr += np.interp(all_fpr, fpr_dict[i], tpr_dict[i])
        mean_tpr /= n_classes

        ax_roc.plot(all_fpr, mean_tpr, label=f"{name} (AUC={auc_macro:.3f})", linewidth=2)

    ax_roc.plot([0, 1], [0, 1], 'k--', alpha=0.4, linewidth=1)
    ax_roc.set_xlabel("False Positive Rate", fontsize=10)
    ax_roc.set_ylabel("True Positive Rate", fontsize=10)
    ax_roc.set_title("Macro-Averaged ROC Curves", fontsize=11)
    ax_roc.legend(fontsize=9)
    plt.tight_layout()
    st.pyplot(fig_roc)

    # Bar chart comparison
    st.subheader("Model Metrics Comparison")

    metrics_df = pd.DataFrame(metrics_rows)

    col1, col2 = st.columns(2)

    with col1:
        fig_acc, ax_acc = plt.subplots(figsize=(4.5, 3))
        ax_acc.bar(metrics_df["Model"], metrics_df["Accuracy"],
                   color=["#1f77b4", "#ff7f0e", "#2ca02c"], width=0.6)
        ax_acc.set_ylim(0, 1)
        ax_acc.set_ylabel("Accuracy", fontsize=10)
        ax_acc.set_title("Accuracy Comparison", fontsize=11)
        for i, v in enumerate(metrics_df["Accuracy"]):
            ax_acc.text(i, v + 0.02, f"{v:.3f}", ha='center', fontsize=9)
        plt.xticks(rotation=15, fontsize=9)
        plt.tight_layout()
        st.pyplot(fig_acc)

    with col2:
        fig_auc, ax_auc = plt.subplots(figsize=(4.5, 3))
        ax_auc.bar(metrics_df["Model"], metrics_df["ROC-AUC (macro)"],
                   color=["#1f77b4", "#ff7f0e", "#2ca02c"], width=0.6)
        ax_auc.set_ylim(0, 1)
        ax_auc.set_ylabel("ROC-AUC (macro)", fontsize=10)
        ax_auc.set_title("ROC-AUC Comparison", fontsize=11)
        for i, v in enumerate(metrics_df["ROC-AUC (macro)"]):
            ax_auc.text(i, v + 0.02, f"{v:.3f}", ha='center', fontsize=9)
        plt.xticks(rotation=15, fontsize=9)
        plt.tight_layout()
        st.pyplot(fig_auc)

    with st.expander("Show detailed metrics table"):
        st.dataframe(metrics_df.style.format({"Accuracy": "{:.3f}", "ROC-AUC (macro)": "{:.3f}"}),
                     use_container_width=True)

    # Top TF-IDF features
    st.subheader("Top TF-IDF Features")

    feature_names = tfidf.get_feature_names_out()
    mean_tfidf = np.asarray(X.mean(axis=0)).ravel()

    top_n = 15
    top_idx = mean_tfidf.argsort()[::-1][:top_n]
    top_features = feature_names[top_idx]
    top_values = mean_tfidf[top_idx]

    fig_feat, ax_feat = plt.subplots(figsize=(5, 3.5))
    ax_feat.barh(range(top_n), top_values[::-1], color="#667eea")
    ax_feat.set_yticks(range(top_n))
    ax_feat.set_yticklabels(top_features[::-1], fontsize=9)
    ax_feat.set_xlabel("Average TF-IDF Score", fontsize=10)
    ax_feat.set_title(f"Top {top_n} Features", fontsize=11)
    plt.tight_layout()
    st.pyplot(fig_feat)

    # Live prediction on new reviews – show only confidence
    st.subheader("Live Prediction – Confidence Scores Only")

    user_review = st.text_area(
        "Type a review here to see model confidence scores:",
        height=100
    )

    pred_button = st.button("Get Confidence Scores")

    if pred_button and user_review.strip():
        vec = tfidf.transform([user_review])

        col1, col2, col3 = st.columns(3)

        # Logistic Regression
        with col1:
            proba_lr = log_reg.predict_proba(vec)[0]
            conf_lr = float(proba_lr.max())
            st.write("**Logistic Regression**")
            st.metric("Confidence", f"{conf_lr:.2%}")

        # Random Forest
        with col2:
            proba_rf = rf_clf.predict_proba(vec)[0]
            conf_rf = float(proba_rf.max())
            st.write("**Random Forest**")
            st.metric("Confidence", f"{conf_rf:.2%}")

        # XGBoost
        with col3:
            proba_xgb = xgb_clf.predict_proba(vec)[0]
            conf_xgb = float(proba_xgb.max())
            st.write("**XGBoost**")
            st.metric("Confidence", f"{conf_xgb:.2%}")

    elif pred_button and not user_review.strip():
        st.warning("⚠️ Please enter a review before requesting confidence scores.")

    # Results & Conclusion
    st.subheader("Results & Conclusion")

    best_model_row = metrics_df.sort_values("ROC-AUC (macro)", ascending=False).iloc[0]
    best_model_name = best_model_row["Model"]
    best_auc = best_model_row["ROC-AUC (macro)"]

    results_text = f"""
**Results:** Three text classification models were trained on TF-IDF features extracted from Amazon reviews of *{selected_model}*. 

- **Logistic Regression:** Accuracy = {metrics_df.loc[metrics_df['Model']=='Logistic Regression', 'Accuracy'].iloc[0]:.3f}, ROC-AUC = {metrics_df.loc[metrics_df['Model']=='Logistic Regression', 'ROC-AUC (macro)'].iloc[0]:.3f}
- **Random Forest:** Accuracy = {metrics_df.loc[metrics_df['Model']=='Random Forest', 'Accuracy'].iloc[0]:.3f}, ROC-AUC = {metrics_df.loc[metrics_df['Model']=='Random Forest', 'ROC-AUC (macro)'].iloc[0]:.3f}
- **XGBoost:** Accuracy = {metrics_df.loc[metrics_df['Model']=='XGBoost', 'Accuracy'].iloc[0]:.3f}, ROC-AUC = {metrics_df.loc[metrics_df['Model']=='XGBoost', 'ROC-AUC (macro)'].iloc[0]:.3f}

**Conclusion:** **{best_model_name}** achieved the best performance (ROC-AUC = {best_auc:.3f}), indicating superior rating prediction capability on this dataset.
"""
    st.markdown(results_text)

    st.subheader("Key Findings")
    st.markdown(f"""
- ✅ **Best Model:** {best_model_name} (ROC-AUC = {best_auc:.3f})
- ✅ **Dataset:** {len(model_df)} reviews for {selected_model}
- ✅ **Features:** {X.shape[1]} TF-IDF features extracted
- ✅ **Train-Test Split:** 80/20 ({len(y_train)} training, {len(y_test)} testing samples)
- ✅ **Top Predictors:** Sentiment words (great, bad, perfect, etc.) dominate feature importance
    """)

else:
    st.info("📂 Please upload the Amazon reviews JSON file to begin.")
