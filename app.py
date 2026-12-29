import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Customer Analytics AI", layout="centered")
st.title("📊 سیستم هوشمند تحلیل و پیش‌بینی رفتار مشتریان")

# بارگذاری مدل‌های ذخیره شده
@st.cache_resource
def load_models():
    kmeans = joblib.load("models/kmeans_segmentation.pkl")
    svm = joblib.load("models/svm_churn_model.pkl")
    return kmeans, svm

kmeans_model, svm_model = load_models()

tab1, tab2 = st.tabs(["🧩 خوشه‌بندی مشتری (K-Means)", "⚠️ پیش‌بینی ریزش مشتری (SVM)"])

# --- تب اول: K-Means ---
with tab1:
    st.subheader("مشخصات مشتری را برای تشخیص گروه (Segment) وارد کنید:")
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("سن (Age)", 18, 80, 30)
        income = st.number_input("درآمد سالانه ($)", 10000, 200000, 50000)
        spending = st.slider("امتیاز خرید (Spending Score)", 1.0, 100.0, 50.0)
    with col2:
        freq = st.number_input("تعداد خرید در سال", 1, 100, 15)
        aov = st.number_input("میانگین مبلغ هر سفارش ($)", 10.0, 1000.0, 100.0)
        visits = st.number_input("تعداد بازدید ماهانه از سایت", 0, 100, 10)

    if st.button("تشخیص خوشه مشتری"):
        input_df = pd.DataFrame([{
            "Age": age,
            "Annual_Income_USD": income,
            "Spending_Score": spending,
            "Purchase_Frequency_Per_Year": freq,
            "Avg_Order_Value_USD": aov,
            "Website_Visits_Per_Month": visits
        }])
        cluster = kmeans_model.predict(input_df)[0]
        names = {
            0: "خوشه ۰: جوانان پرانرژی (بازدید بالا، خرید اقتصادی)",
            1: "خوشه ۱: مشتریان اقتصادی (درآمد و خرید پایین)",
            2: "خوشه ۲: مشتریان VIP (درآمد و خرید بالا)",
            3: "خوشه ۳: ثروتمندان کم‌فعالیت (پتانسیل بالا)"
        }
        st.success(f"نتیجه تحلیل: **{names[cluster]}**")

# --- تب دوم: SVM ---
with tab2:
    st.subheader("مشخصات مشتری را برای پیش‌بینی احتمال ریزش (Churn) وارد کنید:")
    col1, col2 = st.columns(2)
    with col1:
        tenure = st.number_input("سابقه اشتراک (ماه)", 1, 120, 24)
        spend = st.number_input("هزینه ماهانه ($)", 5.0, 500.0, 60.0)
        tickets = st.number_input("تعداد تیکت‌های پشتیبانی", 0, 20, 2)
        days_last = st.number_input("روزهای گذشته از آخرین خرید", 0, 365, 30)
    with col2:
        discount = st.slider("نرخ استفاده از تخفیف", 0.0, 1.0, 0.2)
        tier = st.selectbox("سطح اشتراک", ["Basic", "Standard", "Premium"])
        payment = st.selectbox("روش پرداخت", ["Credit Card", "PayPal", "Bank Transfer"])

    if st.button("پیش‌بینی وضعیت ریزش"):
        input_svm = pd.DataFrame([{
            "Tenure_Months": tenure,
            "Monthly_Spend_USD": spend,
            "Support_Tickets_Count": tickets,
            "Days_Since_Last_Purchase": days_last,
            "Discount_Usage_Rate": discount,
            "Subscription_Tier": tier,
            "Payment_Method": payment
        }])
        prob = svm_model.predict_proba(input_svm)[0][1]
        if prob >= 0.5:
            st.error(f"⚠️ هشدار: احتمال ریزش این مشتری بالا است ({prob*100:.1f}%)")
        else:
            st.success(f"✅ این مشتری احتمالاً ماندگار خواهد بود (احتمال ریزش: {prob*100:.1f}%)")