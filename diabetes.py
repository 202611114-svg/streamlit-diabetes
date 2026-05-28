import streamlit as st
import pandas as pd
import numpy as np
import joblib  # 👈 파일을 불러오기 위해 꼭 필요합니다
import os

# 1. 페이지 설정
st.set_page_config(
    page_title="AI 당뇨병 자가진단 서비스",
    page_icon="🩺",
    layout="wide"
)

# ---------------------------------------------------------
# 2. 모델 및 스케일러 불러오기 (이 부분이 추가되었습니다!)
# ---------------------------------------------------------
@st.cache_resource # 모델을 한 번만 불러오도록 캐싱합니다.
def load_assets():
    # 파일 경로를 현재 파일 위치 기준으로 잡습니다.
    base_path = os.path.dirname(__file__)
    model_path = os.path.join(base_path, 'diabetes_model.pkl')
    scaler_path = os.path.join(base_path, 'diabetes_scaler.pkl')
    
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler

try:
    log_model, scaler = load_assets()
except Exception as e:
    st.error(f"모델 파일을 찾을 수 없습니다. 파일명이 정확한지 확인해 주세요: {e}")
    st.stop() # 파일을 못 찾으면 여기서 멈춤
# ---------------------------------------------------------

# 커스텀 CSS
st.markdown("""
    <style>
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #007BFF;
        color: white;
        font-weight: bold;
    }
    .result-card {
        padding: 20px;
        border-radius: 10px;
        background-color: white;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    </style>
    """, unsafe_allow_html=True)

st.title("🩺 AI 당뇨병 발병 위험도 예측 시스템")
st.markdown("사용자의 신체 지표를 분석하여 향후 당뇨병 발병 가능성을 예측합니다.")
st.divider()

col_input, col_result = st.columns([1, 1.2], gap="large")

with col_input:
    st.subheader("📋 신체 정보 입력")
    row1_1, row1_2 = st.columns(2)
    with row1_1:
        preg = st.number_input("임신 횟수", min_value=0, step=1, value=0)
        glucose = st.number_input("공복 혈당 (mg/dL)", min_value=0, value=100)
    with row1_2:
        bp = st.number_input("혈압 (mmHg)", min_value=0, value=70)
        skin = st.number_input("피부 두께 (mm)", min_value=0, value=20)
        
    row2_1, row2_2 = st.columns(2)
    with row2_1:
        insulin = st.number_input("인슐린 (mu U/ml)", min_value=0, value=80)
        bmi = st.number_input("BMI (비만도)", min_value=0.0, value=25.0, format="%.1f")
        
    row3_1, row3_2 = st.columns(2)
    with row3_1:
        dpf = st.number_input("당뇨병 전율 (DPF)", min_value=0.0, value=0.47, format="%.3f")
    with row3_2:
        age = st.number_input("나이", min_value=1, max_value=120, value=30)
    
    predict_btn = st.button("분석 시작")

with col_result:
    st.subheader("📊 분석 리포트")
    
    if predict_btn:
        try:
            # 입력 데이터 정리 (컬럼명은 학습시 사용한 것과 동일하게!)
            input_data = pd.DataFrame(
                [[preg, glucose, bp, skin, insulin, bmi, dpf, age]],
                columns=['임신횟수', '공복혈당', '혈압', '피부두께', '인슐린', 'BMI', '당뇨병전율', '나이']
            )

            # 스케일링 및 예측
            input_scaled = scaler.transform(input_data)
            predicted = log_model.predict(input_scaled)
            probability = log_model.predict_proba(input_scaled)[0][1]

            # 결과 화면 구성
            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            prob_pct = probability * 100
            
            if predicted[0] == 1:
                st.error(f"### 분석 결과: 당뇨병 위험군")
                st.write(f"발병 가능성이 **{prob_pct:.1f}%**로 높습니다.")
            else:
                st.success(f"### 분석 결과: 정상 범위")
                st.write(f"발병 가능성이 **{prob_pct:.1f}%**로 낮습니다.")
            
            st.progress(probability)
            
            st.markdown("---")
            m1, m2, m3 = st.columns(3)
            m1.metric("혈당", f"{glucose}", delta="주의" if glucose > 125 else "정상", delta_color="inverse")
            m2.metric("BMI", f"{bmi}", delta="과체중" if bmi > 25 else "정상", delta_color="inverse")
            m3.metric("확률", f"{prob_pct:.1f}%")
            st.markdown('</div>', unsafe_allow_html=True)

        except Exception as e:
            st.error(f"데이터 처리 중 오류 발생: {e}")
    else:
        st.info("왼쪽 정보를 입력한 뒤 '분석 시작'을 눌러주세요.")