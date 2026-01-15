import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(page_title="AI Decision Support System", layout="wide")
st.title("AI Decision Support System (TOPSIS)")
st.markdown("This system helps you find the best alternative by comparing distances to ideal solutions.")

st.sidebar.header("Configure Criteria")
num_criteria = st.sidebar.number_input("Number of Criteria", min_value=1, max_value=10, value=3)

st.header("Input Decision Matrix")
cols = [f"Criteria {i + 1}" for i in range(num_criteria)]
default_df = pd.DataFrame(
    [[10, 20, 30], [15, 25, 35], [20, 10, 40]],
    columns=cols[:3] if num_criteria >= 3 else cols,
    index=["Alt A", "Alt B", "Alt C"]
)
data = st.data_editor(default_df, num_rows="dynamic")

st.sidebar.header("Set Weights & Types")
weights = []
types = []

for col in data.columns:
    w = st.sidebar.slider(f"Weight for {col}", 0.0, 1.0, 1.0 / len(data.columns))
    weights.append(w)
    t = st.sidebar.toggle(f"Is {col} a Benefit?", value=True)
    types.append(t)

if st.button("Run AI Assessment"):
    matrix = data.to_numpy()
    weights = np.array(weights)

    norm_matrix = matrix / np.sqrt((matrix ** 2).sum(axis=0))

    weighted_matrix = norm_matrix * weights

    v_pos = np.array(
        [weighted_matrix[:, i].max() if types[i] else weighted_matrix[:, i].min() for i in range(len(types))])
    v_neg = np.array(
        [weighted_matrix[:, i].min() if types[i] else weighted_matrix[:, i].max() for i in range(len(types))])

    s_pos = np.sqrt(((weighted_matrix - v_pos) ** 2).sum(axis=1))
    s_neg = np.sqrt(((weighted_matrix - v_neg) ** 2).sum(axis=1))

    performance_score = s_neg / (s_pos + s_neg)

    st.header("AI Analysis Results")

    results = data.copy()
    results['Performance Score'] = performance_score
    results['Rank'] = results['Performance Score'].rank(ascending=False)

    st.subheader("Final Rankings")
    st.dataframe(results.sort_values(by='Rank'))

    st.subheader("Visual Performance Comparison")
    fig = px.bar(
        results.reset_index(),
        x='index',
        y='Performance Score',
        color='Performance Score',
        labels={'index': 'Alternatives', 'Performance Score': 'AI Score'},
        template="plotly_white"
    )
    st.plotly_chart(fig)

    st.success(f"Recommended Decision: **{results['Performance Score'].idxmax()}**")