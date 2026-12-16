from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_DIR = Path(__file__).resolve().parent
NUMERIC_FEATURES = ["registration_day", "age", "total_amount", "total_quantity"]
FEATURES = [*NUMERIC_FEATURES, "gender"]
SILVER_THRESHOLD = 0.5


def load_customer_profiles() -> pd.DataFrame:
    orders = pd.read_csv(
        DATA_DIR / "訂單資料.csv",
        encoding="utf-8-sig",
        usecols=["order_id", "customer_id", "payment_status", "order_status"],
        dtype={"order_id": "string", "customer_id": "string"},
    )
    items = pd.read_csv(
        DATA_DIR / "訂單明細資料.csv",
        encoding="utf-8-sig",
        usecols=["order_id", "quantity", "subtotal"],
        dtype={"order_id": "string", "quantity": "int64", "subtotal": "float64"},
    )
    customers = pd.read_csv(
        DATA_DIR / "客戶資料.csv",
        encoding="utf-8-sig",
        usecols=["customer_id", "gender", "registration_date", "age", "membership_level"],
        dtype={"customer_id": "string", "gender": "string", "age": "Int64"},
    )
    if items[["order_id", "subtotal"]].isna().any().any():
        raise ValueError("訂單明細的訂單編號與小計不能留空。")

    eligible = orders["payment_status"].eq("已付款") & orders["order_status"].ne("已取消")
    purchased_items = items.merge(
        orders.loc[eligible, ["order_id", "customer_id"]], on="order_id", validate="many_to_one"
    )
    purchase_totals = purchased_items.groupby("customer_id", as_index=False).agg(
        total_amount=("subtotal", "sum"),
        total_quantity=("quantity", "sum"),
    )
    profiles = customers.dropna(
        subset=["customer_id", "gender", "registration_date", "age", "membership_level"]
    ).merge(purchase_totals, on="customer_id", how="left", validate="one_to_one")
    profiles["registration_day"] = pd.to_datetime(
        profiles["registration_date"], format="ISO8601"
    ).map(date.toordinal)
    profiles["total_amount"] = profiles["total_amount"].fillna(0)
    profiles["total_quantity"] = profiles["total_quantity"].fillna(0).astype(int)
    return profiles[FEATURES].assign(
        is_silver=profiles["membership_level"].eq("銀卡會員").astype(int)
    )


@st.cache_data(show_spinner="正在訓練銀卡會員分類模型…")
def train_classifier(profiles: pd.DataFrame) -> tuple[Pipeline, float | None]:
    features = profiles[FEATURES]
    labels = profiles["is_silver"]
    customers_per_class = labels.value_counts()
    if len(customers_per_class) != 2:
        raise ValueError("訓練資料需要同時包含銀卡會員與其他會員。")

    preprocessing = ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("gender", OneHotEncoder(handle_unknown="ignore"), ["gender"]),
        ]
    )
    model = make_pipeline(preprocessing, LogisticRegression(class_weight="balanced"))

    accuracy = None
    fold_count = min(5, int(customers_per_class.min()))
    if fold_count >= 2:
        validation = StratifiedKFold(n_splits=fold_count, shuffle=True, random_state=42)
        validation_scores = cross_val_predict(
            model, features, labels, cv=validation, method="predict_proba"
        )
        validation_labels = validation_scores[:, 1] >= SILVER_THRESHOLD
        accuracy = balanced_accuracy_score(labels, validation_labels)

    return model.fit(features, labels), accuracy


def show_membership_prediction() -> None:
    st.title("銀卡會員預測")
    st.caption("輸入客戶資料與累計購買紀錄，查看模型是否偏向銀卡會員。")
    try:
        profiles = load_customer_profiles()
        model, accuracy = train_classifier(profiles)
    except FileNotFoundError as error:
        st.error(f"找不到 {Path(error.filename).name}。請將 CSV 放在 main.py 所在的目錄。")
        return
    except (OSError, ValueError) as error:
        st.error(f"無法準備銀卡會員分類模型。{error}")
        return

    form_column, result_column = st.columns([3, 2])
    with form_column.form("silver_membership_prediction"):
        st.subheader("客戶資料與購買紀錄")
        gender_column, date_column, age_column = st.columns(3)
        gender = gender_column.selectbox("性別", sorted(profiles["gender"].unique().tolist()))
        registration_date = date_column.date_input(
            "註冊日期",
            value=date.fromordinal(int(profiles["registration_day"].median())),
            min_value=date(1900, 1, 1),
            max_value=date.today(),
            format="YYYY/MM/DD",
        )
        age = age_column.number_input("年齡", min_value=0, value=int(profiles["age"].median()))
        amount_column, quantity_column = st.columns(2)
        total_amount = amount_column.number_input(
            "曾購買的金額總數",
            min_value=0.0,
            value=round(float(profiles["total_amount"].median()), 2),
            step=1.0,
            format="%.2f",
            help="累計已付款且未取消訂單的折扣後商品金額，不含運費。",
        )
        total_quantity = quantity_column.number_input(
            "曾購買的數量",
            min_value=0,
            value=int(profiles["total_quantity"].median()),
            help="累計已付款且未取消訂單的商品件數。",
        )
        submitted = st.form_submit_button("開始預測", type="primary")

    with result_column.container(border=True):
        st.subheader("預測結果")
        if submitted:
            profile = pd.DataFrame(
                [
                    {
                        "registration_day": registration_date.toordinal(),
                        "age": age,
                        "total_amount": total_amount,
                        "total_quantity": total_quantity,
                        "gender": gender,
                    }
                ]
            )
            silver_score = float(model.predict_proba(profile)[0, 1])
            if silver_score >= SILVER_THRESHOLD:
                st.success("模型偏向銀卡會員")
            else:
                st.info("模型偏向其他會員等級")
            st.metric("銀卡分類分數", f"{silver_score:.1%}", help="分類門檻為 50%。")
        else:
            st.caption("提交客戶資料後，這裡會顯示分類結果與分數。")

        st.caption("CSV 只記錄現有會員等級。分數表示模型依據客戶資料所得的分類傾向。")
        if accuracy is not None:
            validation_summary = f"以客戶為單位交叉驗證的平衡準確率為 {accuracy:.1%}（基準為 50%）。"
            if accuracy <= 0.5:
                st.warning(f"{validation_summary}目前模型的辨識能力有限。")
            else:
                st.caption(validation_summary)
