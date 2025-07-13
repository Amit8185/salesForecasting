# app.py
import os
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.metrics import root_mean_squared_error, r2_score

# Set folder paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
DATA_DIR = os.path.join(BASE_DIR, 'data')

# Load models
@st.cache_resource
def load_models():
    return {
        "LightGBM (Tuned)": joblib.load(os.path.join(MODELS_DIR, 'best_lgb_model.pkl')),
        "XGBoost (Tuned)": joblib.load(os.path.join(MODELS_DIR, 'best_xgb_model.pkl')),
        "Random Forest": joblib.load(os.path.join(MODELS_DIR, 'rf_model.pkl'))
    }

# Load SHAP explainers (avoid hashing models dict)
@st.cache_resource
def load_explainers(_models):
    explainers = {}
    for name, model in _models.items():
        explainers[name] = shap.TreeExplainer(model)
    return explainers

# Compute global SHAP importances
@st.cache_data
def compute_global_shap(_explainer, X):
    shap_vals = _explainer.shap_values(X)
    # For tree models shap_values returns list for classification, but here regression returns array
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[0]
    mean_abs = np.abs(shap_vals).mean(axis=0)
    df = pd.DataFrame({
        'feature': X.columns,
        'importance': mean_abs
    }).sort_values('importance', ascending=False)
    return df

# Load data
@st.cache_data
def load_cleaned_data():
    return pd.read_csv(os.path.join(DATA_DIR, 'Cleaned_Train.csv'))

@st.cache_data
def load_id_data():
    return pd.read_csv(os.path.join(DATA_DIR, 'Cleaned_Train_With_ID.csv'))

# Model evaluation helper
def evaluate_model(model, X, y_log):
    y_pred_log = model.predict(X)
    r2 = r2_score(y_log, y_pred_log)
    y_actual = np.expm1(y_log)
    y_pred = np.expm1(y_pred_log)
    rmse = root_mean_squared_error(y_actual, y_pred)
    return y_pred, rmse, r2

# Main app
def main():
    st.title("📊 Sales Prediction App")
    st.markdown("Predict **Item_Outlet_Sales** with predictive and BI features.")

    # Sidebar navigation
    st.sidebar.title("🔧 App Navigation")
    page = st.sidebar.radio("Choose a Page", [
        "Model Evaluation",
        "Outlet-Level Forecasting",
        "Inventory Health Dashboard",
        "Global Feature Importance",
        "Explainability"
    ])

    # Load resources
    models = load_models()
    explainers = load_explainers(models)
    data = load_cleaned_data()
    id_df = load_id_data()

    # Align identifiers
    if 'Item_Identifier' in id_df.columns and len(id_df) == len(data):
        data['Item_Identifier'] = id_df['Item_Identifier'].values
    else:
        data['Item_Identifier'] = np.nan

    # Prepare features and target
    if 'Item_Outlet_Sales' not in data.columns:
        st.error("Target 'Item_Outlet_Sales' missing.")
        return
    y_log = data['Item_Outlet_Sales']
    X_full = data.drop(columns=['Item_Outlet_Sales', 'Item_Identifier'])

    # Page: Model Evaluation
    if page == "Model Evaluation":
        st.subheader("Cleaned Data Sample")
        st.write(data.head())
        options = list(models.keys()) + ["Compare All Models"]
        choice = st.selectbox("Choose a Model", options)
        if st.button("🔮 Predict Sales"):
            if choice == "Compare All Models":
                st.subheader("📊 Model Performance Comparison")
                metrics = []
                cols = st.columns(len(models))
                for idx, (name, m) in enumerate(models.items()):
                    y_pred, rmse, r2 = evaluate_model(m, X_full, y_log)
                    metrics.append((name, rmse, r2))
                    with cols[idx]:
                        st.markdown(f"**{name}**")
                        st.write(f"RMSE: {rmse:.2f}")
                        st.write(f"R²: {r2:.4f}")
                        y_act = np.expm1(y_log)
                        fig, ax = plt.subplots()
                        sns.regplot(x=y_act, y=y_pred, ax=ax,
                                    line_kws={"color": "red"}, scatter_kws={"alpha": 0.3}, ci=None)
                        ax.set_xlabel("Actual Sales (₹)")
                        ax.set_ylabel("Predicted Sales (₹)")
                        st.pyplot(fig)
                st.subheader("📋 Summary Table")
                st.write(pd.DataFrame(metrics, columns=["Model", "RMSE", "R²"]))
            else:
                m = models[choice]
                y_pred, rmse, r2 = evaluate_model(m, X_full, y_log)
                y_act = np.expm1(y_log)
                df_disp = pd.DataFrame({
                    'Item_Identifier': data['Item_Identifier'],
                    'Actual_Sales': y_act,
                    'Predicted_Sales': y_pred
                })
                st.subheader("🔍 Prediction Output")
                st.write(df_disp.head(10))
                st.success(f"RMSE: {rmse:.2f}  ")
                st.success(f"R²: {r2:.4f}  ")
                st.subheader(f"📈 Actual vs Predicted - {choice}")
                fig, ax = plt.subplots()
                sns.regplot(x=y_act, y=y_pred, ax=ax,
                            line_kws={"color": "red"}, scatter_kws={"alpha": 0.3}, ci=None)
                ax.set_xlabel("Actual Sales (₹)")
                ax.set_ylabel("Predicted Sales (₹)")
                st.pyplot(fig)

    # Page: Outlet-Level Forecasting
    elif page == "Outlet-Level Forecasting":
        st.subheader("🏪 Outlet-Level Sales Forecasting")
        choice = st.selectbox("Select a Model", list(models.keys()))
        m = models[choice]
        y_pred = np.expm1(m.predict(X_full))
        y_act = np.expm1(y_log)
        df_out = data.copy()
        df_out['Actual_Sales'] = y_act
        df_out['Predicted_Sales'] = y_pred
        grp = df_out.groupby('Outlet_Identifier')[['Actual_Sales', 'Predicted_Sales']].sum().reset_index()
        grp['Perc_Diff'] = (grp['Actual_Sales'] - grp['Predicted_Sales']) / grp['Predicted_Sales'] * 100
        grp['Performance'] = grp['Perc_Diff'].apply(lambda x: 'Overperforming' if x >= 20 else ('Underperforming' if x <= -15 else 'Normal'))
        sel = st.selectbox("Filter by Performance", ['All', 'Overperforming', 'Normal', 'Underperforming'])
        df_show = grp if sel == 'All' else grp[grp['Performance'] == sel]
        st.write(df_show.sort_values('Perc_Diff', ascending=False))
        st.subheader("📉 Visual Comparison by Outlet")
        fig, ax = plt.subplots(figsize=(10, 6))
        df_vis = df_show.sort_values('Actual_Sales', ascending=False)
        ax.bar(df_vis['Outlet_Identifier'], df_vis['Actual_Sales'], alpha=0.6, label='Actual')
        ax.bar(df_vis['Outlet_Identifier'], df_vis['Predicted_Sales'], alpha=0.6, label='Predicted')
        ax.set_xlabel('Outlet'); ax.set_ylabel('Total Sales (₹)'); ax.legend()
        st.pyplot(fig)

    # Page: Inventory Health Dashboard
    elif page == "Inventory Health Dashboard":
        st.subheader("🧰 Inventory Health Check")
        choice = st.selectbox("Select a Model", list(models.keys()))
        m = models[choice]
        y_pred = np.expm1(m.predict(X_full))
        y_act = np.expm1(y_log)
        df_inv = data.copy()
        df_inv['Actual_Sales'] = y_act
        df_inv['Predicted_Sales'] = y_pred
        df_inv['Error'] = df_inv['Actual_Sales'] - df_inv['Predicted_Sales']
        df_inv['Perc_Diff'] = df_inv['Error'] / df_inv['Predicted_Sales'] * 100
        df_inv['Inventory_Status'] = df_inv['Perc_Diff'].apply(lambda x: 'Overstocked' if x >= 25 else ('Understocked' if x <= -25 else 'Healthy'))
        under = df_inv[df_inv['Inventory_Status'] == 'Understocked']
        over = df_inv[df_inv['Inventory_Status'] == 'Overstocked']
        st.subheader("⚠️ Top Understocked Items")
        st.write(under[['Item_Identifier', 'Outlet_Identifier', 'Actual_Sales', 'Predicted_Sales', 'Perc_Diff']]
                 .sort_values('Perc_Diff').head(5))
        st.subheader("🔼 Top Overstocked Items")
        st.write(over[['Item_Identifier', 'Outlet_Identifier', 'Actual_Sales', 'Predicted_Sales', 'Perc_Diff']]
                 .sort_values('Perc_Diff', ascending=False).head(5))
        st.markdown('---')
        st.subheader("🏭 Inventory Health by Outlet")
        summary = df_inv.groupby(['Outlet_Identifier', 'Inventory_Status']).size().unstack(fill_value=0)
        st.bar_chart(summary)
        st.markdown('---')
        st.subheader("📝 Actionable Insights")
        for _, row in under.sort_values('Perc_Diff').head(3).iterrows():
            st.markdown(f"- **{row['Item_Identifier']}** at **{row['Outlet_Identifier']}** is **Understocked** — consider restocking or upselling.")
        for _, row in over.sort_values('Perc_Diff', ascending=False).head(3).iterrows():
            st.markdown(f"- **{row['Item_Identifier']}** at **{row['Outlet_Identifier']}** is **Overstocked** — consider discounts or promotions.")
        st.markdown('---')
        st.subheader("🏆 Top & Bottom Selling Items")
        item_sales = df_inv.groupby('Item_Identifier')['Actual_Sales'].sum().sort_values(ascending=False)
        st.write("🏆 Top 5 Selling Items:")
        st.write(item_sales.head(5))
        st.write("📉 Bottom 5 Selling Items:")
        st.write(item_sales.tail(5))

    # Page: Global Feature Importance
    elif page == "Global Feature Importance":
        st.subheader("🌎 Global Feature Importance")
        model_choice = st.selectbox("Choose Model", list(models.keys()))
        explainer = explainers[model_choice]
        df_imp = compute_global_shap(explainer, X_full)
        top_n = st.slider("Number of features to display", 5, 20, 10)
        top_df = df_imp.head(top_n)
        fig, ax = plt.subplots(figsize=(8, top_n * 0.4))
        ax.barh(top_df['feature'][::-1], top_df['importance'][::-1], color='skyblue')
        ax.set_xlabel('Mean |SHAP value|')
        ax.set_ylabel('Feature')
        ax.set_title(f"Top {top_n} Features by Global SHAP Importance")
        st.pyplot(fig)
        if st.checkbox("Show model's built-in feature_importances_"):
            mi = models[model_choice].feature_importances_
            df_native = pd.DataFrame({'feature': X_full.columns, 'importance': mi}).sort_values('importance', ascending=False)
            st.subheader("Model Built-in Importances")
            st.bar_chart(df_native.set_index('feature').head(top_n))

    # Page: Explainability
    else:
        st.subheader("🧩 Explainability")
        model_choice = st.selectbox("Select Model", list(models.keys()))
        explainer = explainers[model_choice]
        outlet = st.selectbox("Choose Outlet", sorted(data['Outlet_Identifier'].unique()))
        item = st.selectbox("Choose Item", sorted(data['Item_Identifier'].dropna().unique()))
        if st.button("🔍 Explain Prediction"):
            row = data[(data['Outlet_Identifier'] == outlet) & (data['Item_Identifier'] == item)]
            if row.empty:
                st.warning("Selected combination not found in dataset.")
            else:
                X_row = row.drop(columns=['Item_Outlet_Sales', 'Item_Identifier']).iloc[0:1]
                shap_vals = explainer.shap_values(X_row)[0]
                feats = X_row.columns.tolist()
                df_shap = pd.DataFrame({'feature': feats, 'shap': shap_vals})
                df_shap['abs_shap'] = df_shap['shap'].abs()
                top_feats = df_shap.sort_values('abs_shap', ascending=False).head(5)

                # Plot local SHAP values
                fig, ax = plt.subplots()
                ax.barh(top_feats['feature'], top_feats['shap'], color='skyblue')
                ax.set_xlabel('SHAP value')
                ax.set_ylabel('Feature')
                ax.set_title(f"Top Features for {item} @ Outlet {outlet}")
                st.pyplot(fig)

                # Enhanced summary layout
                pos = top_feats[top_feats['shap'] > 0]['feature'].tolist()
                neg = top_feats[top_feats['shap'] < 0]['feature'].tolist()
                st.markdown("### Explanation Summary")
                summary_md = (
                    f"**Item:** {item}  \n"
                    f"**Outlet:** {outlet}  \n\n"
                    f"🔼 **Positive Drivers:** {', '.join(pos) if pos else 'None'}  \n"
                    f"🔽 **Negative Drivers:** {', '.join(neg) if neg else 'None'}"
                )
                st.info(summary_md)

if __name__ == '__main__':
    main()



