# eda_section.py
import streamlit as st
import pandas as pd
import os
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

def load_battery_data():
    data_files = {
        "NASA (B0005, B0006, B0007)": r"C:\Users\USER\Documents\카카오톡 받은 파일\battery_dashboard\battery_dashboard\final_preprocessed_data\nasa_nasa_full_B0005_B0006_B0007_train_df.csv",
        "CS2 (CS2-35)": r"C:\Users\USER\Documents\카카오톡 받은 파일\battery_dashboard\battery_dashboard\final_preprocessed_data\cs2_cs2_full_CS2-35_train_df.csv"
    }
    selected = st.selectbox("📂 분석할 데이터셋 선택", list(data_files.keys()))
    df = pd.read_csv(data_files[selected])
    st.success(f"{selected} 데이터 로드 완료")
    return df, selected

def run_battery_eda(df, file_label):
    st.markdown(f"### 📊 EDA 결과: {file_label}")

    st.write("컬럼 목록:", df.columns.tolist())  # 디버깅용 컬럼 출력

    # 배터리 ID 리스트
    battery_ids = df['battery_id'].unique()
    selected_battery = st.selectbox("🔋 배터리 선택", battery_ids)

    df_batt = df[df['battery_id'] == selected_battery]

    # 1. SoH 변화
    soh_cycle = df_batt.groupby('cycle')['SoH'].mean().reset_index()
    fig1 = px.line(soh_cycle, x='cycle', y='SoH', title="🔻 SoH 변화 (사이클별)")
    st.plotly_chart(fig1, use_container_width=True)

    # 2. 사이클별 평균 전압 (Voltage_measured)
    voltage_cycle = df_batt.groupby('cycle')['Voltage_measured'].mean().reset_index()
    fig2 = px.line(voltage_cycle, x='cycle', y='Voltage_measured', title="🔋 사이클별 평균 전압")
    st.plotly_chart(fig2, use_container_width=True)

    # 3. 전압 하강 곡선 (10 사이클 단위 그라데이션)
    st.markdown("### 📉 전압 하강 곡선 (10 사이클 단위)")
    fig3 = go.Figure()
    max_cycle = df_batt['cycle'].max()
    for c in range(1, max_cycle + 1, 10):
        slice_df = df_batt[df_batt['cycle'] == c]
        fig3.add_trace(go.Scatter(
            x=slice_df['Time'], y=slice_df['Voltage_measured'],
            mode='lines',
            name=f"cycle {c}",
            line=dict(color=f"rgba(0,0,255,{0.1 + 0.9*(c/max_cycle)})")
        ))
    fig3.update_layout(title="🔻 전압 하강 곡선 (10단위 그라데이션)", xaxis_title="Time", yaxis_title="Voltage_measured")
    st.plotly_chart(fig3, use_container_width=True)

    # 4. 상관관계 히트맵
    st.markdown("### 🔄 변수 간 상관관계")
    numeric_cols = df_batt.select_dtypes(include=np.number)
    corr = numeric_cols.corr()
    fig4 = px.imshow(corr, text_auto=True, aspect="auto", title="📈 Correlation Heatmap")
    st.plotly_chart(fig4, use_container_width=True)
