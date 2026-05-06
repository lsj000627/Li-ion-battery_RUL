# main.py

import streamlit as st
from eda_section import load_battery_data, run_battery_eda  # ✅ EDA 함수 import

# 페이지 설정
st.set_page_config(page_title="Battery Dashboard", layout="wide")

# 사이드바 메뉴
menu = st.sidebar.selectbox(
    "메뉴를 선택하세요",
    (
        "EDA",
        "모델 불러오기 및 예측",
        "파인튜닝",
        "Loss 시각화",
        "모델 성능 평가",
        "PINNs 파라미터 시각화"
    )
)

st.title("🔋 배터리 예측 대시보드")

# 각 메뉴에 따라 분기
if menu == "EDA":
    st.subheader("🔍 배터리 데이터 EDA")
    
    # ✅ 데이터 로드 + 시각화 실행
    df, label = load_battery_data()
    run_battery_eda(df, label)

elif menu == "모델 불러오기 및 예측":
    st.subheader("📦 저장된 모델로 배터리 예측")

elif menu == "파인튜닝":
    st.subheader("🛠️ 모델 파인튜닝")

elif menu == "Loss 시각화":
    st.subheader("📉 학습 Loss 시각화")

elif menu == "모델 성능 평가":
    st.subheader("📊 모델 성능 평가")

elif menu == "PINNs 파라미터 시각화":
    st.subheader("📈 PINNs 파라미터 변화 시각화")
