from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error


DATA_DIR = Path(__file__).resolve().parent


def load_order_history() -> pd.DataFrame:
    orders = pd.read_csv(
        DATA_DIR / "訂單資料.csv",
        encoding="utf-8-sig",
        usecols=["order_id", "order_date"],
        dtype={"order_id": "string"},
    )
    items = pd.read_csv(
        DATA_DIR / "訂單明細資料.csv",
        encoding="utf-8-sig",
        usecols=["order_id", "product_id", "quantity", "discount", "subtotal"],
        dtype={"order_id": "string", "product_id": "string", "quantity": "Int64"},
    )
    products = pd.read_csv(
        DATA_DIR / "商品資料.csv",
        encoding="utf-8-sig",
        usecols=["product_id", "category"],
        dtype={"product_id": "string", "category": "string"},
    )
    orders["order_date"] = pd.to_datetime(orders["order_date"], format="ISO8601", utc=True)
    history = items.merge(orders, on="order_id", how="left", validate="many_to_one").merge(
        products, on="product_id", how="left", validate="many_to_one"
    )
    if history.empty:
        raise ValueError("至少需要一筆歷史訂單明細才能訓練模型。")
    if history.isna().any().any():
        raise ValueError("訂單明細須有完整的日期、商品分類、件數、折扣率與小計。")
    if not history["discount"].between(0, 1).all() or not history["quantity"].gt(0).all():
        raise ValueError("歷史訂單的折扣率須介於 0 到 1，商品件數須大於 0。")
    return history


def category_quantities(items: pd.DataFrame) -> pd.DataFrame:
    discounted_quantity = items["quantity"] * (1 - items["discount"])
    return (
        items.assign(discounted_quantity=discounted_quantity)
        .groupby(["order_id", "category"])["discounted_quantity"]
        .sum()
        .unstack(fill_value=0)
    )


@st.cache_data(show_spinner="正在訓練訂單金額模型…")
def train_regressor(history: pd.DataFrame) -> tuple[LinearRegression, float | None, int]:
    totals = (
        history.groupby("order_id")
        .agg(order_date=("order_date", "first"), amount=("subtotal", "sum"))
        .sort_values("order_date", kind="stable")
    )
    features = category_quantities(history).loc[totals.index]

    model = LinearRegression(fit_intercept=False, positive=True)
    validation_error = None
    split = len(totals) * 4 // 5
    if split:
        model.fit(features.iloc[:split], totals["amount"].iloc[:split])
        validation_predictions = model.predict(features.iloc[split:])
        validation_error = mean_absolute_error(totals["amount"].iloc[split:], validation_predictions)

    return model.fit(features, totals["amount"]), validation_error, len(totals) - split


def predict_subtotal(model: LinearRegression, basket: pd.DataFrame) -> float:
    basket = basket.dropna(how="all")
    if basket.empty or basket.isna().any().any():
        raise ValueError("請至少填寫一筆完整的商品明細。")
    if not basket["category"].isin(model.feature_names_in_).all():
        raise ValueError("請從清單選擇商品分類。")
    if not basket["quantity"].ge(1).all() or not basket["quantity"].mod(1).eq(0).all():
        raise ValueError("商品件數須為大於 0 的整數。")
    if not basket["discount_percent"].between(0, 100).all():
        raise ValueError("折扣率須介於 0% 到 100%。")

    prediction_items = basket.assign(order_id="prediction", discount=basket["discount_percent"] / 100)
    features = category_quantities(prediction_items).reindex(columns=model.feature_names_in_, fill_value=0)
    return float(model.predict(features)[0])


def show_order_forecast() -> None:
    st.title("訂單金額預測")
    st.caption("輸入商品明細與運費，估算折扣後的整筆訂單金額。")
    try:
        model, validation_error, validation_orders = train_regressor(load_order_history())
    except FileNotFoundError as error:
        st.error(f"找不到 {Path(error.filename).name}。請將 CSV 放在 main.py 所在的目錄。")
        return
    except (OSError, ValueError) as error:
        st.error(f"無法準備訂單金額預測模型。{error}")
        return

    categories = model.feature_names_in_.tolist()
    form_column, result_column = st.columns([3, 2])
    with form_column.form("order_amount_forecast"):
        st.subheader("商品明細")
        basket = st.data_editor(
            pd.DataFrame({"category": [categories[0]], "quantity": [1], "discount_percent": [0.0]}),
            key="order_forecast_basket",
            num_rows="dynamic",
            hide_index=True,
            width="stretch",
            column_config={
                "category": st.column_config.SelectboxColumn("商品分類", options=categories, required=True),
                "quantity": st.column_config.NumberColumn("件數", min_value=1, step=1, default=1, required=True),
                "discount_percent": st.column_config.NumberColumn(
                    "折扣率（%）",
                    min_value=0.0,
                    max_value=100.0,
                    step=1.0,
                    default=0.0,
                    format="%.2f",
                    required=True,
                    help="例如打九折填 10，原價填 0。",
                ),
            },
        )
        shipping_fee = st.number_input("運費", min_value=0.0, value=0.0, step=1.0, format="%.2f")
        submitted = st.form_submit_button("預測訂單金額", type="primary")

    with result_column.container(border=True):
        st.subheader("預測結果")
        if submitted:
            try:
                subtotal = predict_subtotal(model, basket)
            except ValueError as error:
                st.error(str(error))
            else:
                st.metric("預測訂單金額", f"{subtotal + shipping_fee:,.2f}")
                st.caption(f"預測商品小計 {subtotal:,.2f} ＋ 運費 {shipping_fee:,.2f}")
        else:
            st.caption("按下「預測訂單金額」即可查看估算結果。")
        st.caption("模型依歷史訂單與商品分類估算。同類商品的價格差異會影響結果。")
        if validation_error is not None:
            st.caption(f"最近 {validation_orders} 筆歷史訂單的商品小計平均絕對誤差為 {validation_error:,.2f}。")
