from pathlib import Path

import pandas as pd
import streamlit as st

from membership import show_membership_prediction
from order_forecast import show_order_forecast


DATA_DIR = Path(__file__).resolve().parent


def load_sales() -> tuple[pd.DataFrame, pd.DataFrame]:
    orders = pd.read_csv(
        DATA_DIR / "訂單資料.csv",
        encoding="utf-8-sig",
        usecols=["order_id", "customer_id", "order_date", "payment_status", "order_status"],
        dtype={"order_id": "string", "customer_id": "string"},
    )
    items = pd.read_csv(
        DATA_DIR / "訂單明細資料.csv",
        encoding="utf-8-sig",
        usecols=["order_id", "product_id", "subtotal"],
        dtype={"order_id": "string", "product_id": "string"},
    )
    customers = pd.read_csv(
        DATA_DIR / "客戶資料.csv",
        encoding="utf-8-sig",
        usecols=["customer_id", "gender"],
        dtype={"customer_id": "string", "gender": "string"},
    )
    products = pd.read_csv(
        DATA_DIR / "商品資料.csv",
        encoding="utf-8-sig",
        usecols=["product_id", "category"],
        dtype={"product_id": "string", "category": "string"},
    )

    orders["order_date"] = pd.to_datetime(orders["order_date"], format="ISO8601", utc=True)
    items["subtotal"] = pd.to_numeric(items["subtotal"])
    if orders["order_date"].isna().any() or items["subtotal"].isna().any():
        raise ValueError("訂單日期與訂單明細小計不能留空。")

    orders["year"] = orders["order_date"].dt.year
    orders["month"] = orders["order_date"].dt.month
    eligible = orders["payment_status"].eq("已付款") & orders["order_status"].ne("已取消")
    sales = (
        items.merge(
            orders.loc[eligible, ["order_id", "customer_id", "year", "month"]],
            on="order_id",
            validate="many_to_one",
        )
        .merge(customers, on="customer_id", how="left", validate="many_to_one")
        .merge(products, on="product_id", how="left", validate="many_to_one")
    )
    sales["gender"] = sales["gender"].fillna("未提供")
    sales["category"] = sales["category"].fillna("未分類")
    return orders, sales


def summarize_years(orders: pd.DataFrame, sales: pd.DataFrame) -> pd.DataFrame:
    order_count = orders.groupby("year")["order_id"].nunique()
    revenue = sales.groupby("year")["subtotal"].sum().reindex(order_count.index, fill_value=0)
    return pd.DataFrame(
        {
            "總營收": revenue,
            "訂單數": order_count,
            "平均每筆訂單營收": revenue / order_count,
        }
    ).sort_index(ascending=False)


def show_charts(year_orders: pd.DataFrame, year_sales: pd.DataFrame) -> None:
    months = range(int(year_orders["month"].min()), int(year_orders["month"].max()) + 1)
    monthly_revenue = year_sales.groupby("month")["subtotal"].sum().reindex(months, fill_value=0)
    monthly = pd.DataFrame(
        {"月份": [f"{month:02d} 月" for month in months], "營收": monthly_revenue.values}
    )
    with st.container(border=True):
        st.subheader("每月營收趨勢")
        st.line_chart(monthly, x="月份", y="營收", color="#0F766E", height=280)

    gender_column, category_column = st.columns([2, 3])
    for column, field, label, title, color in (
        (gender_column, "gender", "性別", "各性別營收", "#2563EB"),
        (category_column, "category", "商品分類", "各商品分類營收", "#0F766E"),
    ):
        with column.container(border=True):
            st.subheader(title)
            if year_sales.empty:
                st.info("此年度無符合營收口徑的商品明細。")
                continue

            breakdown = (
                year_sales.groupby(field, as_index=False)["subtotal"]
                .sum()
                .rename(columns={field: label, "subtotal": "營收"})
            )
            st.bar_chart(
                breakdown,
                x=label,
                y="營收",
                horizontal=True,
                sort="-營收",
                color=color,
                height=300,
            )


def show_overview() -> None:
    st.title("電商營收總覽")
    try:
        orders, sales = load_sales()
    except FileNotFoundError as error:
        st.error(f"找不到 {Path(error.filename).name}。請將四份 CSV 放在 main.py 所在的目錄。")
        return
    except (OSError, ValueError) as error:
        st.error(f"無法讀取電商資料。{error}")
        return

    if orders.empty:
        st.info("訂單資料目前沒有紀錄。")
        return

    annual = summarize_years(orders, sales)
    heading, filter_column = st.columns([3, 1], vertical_alignment="center")
    with filter_column:
        year = st.selectbox("報表年度", annual.index.tolist())
    year_orders = orders.loc[orders["year"].eq(year)]
    year_sales = sales.loc[sales["year"].eq(year)]

    first_date = year_orders["order_date"].min().date()
    last_date = year_orders["order_date"].max().date()
    with heading:
        st.subheader(f"{year} 年營收指標")
        st.caption(f"訂單資料涵蓋 {first_date:%Y/%m/%d} 至 {last_date:%Y/%m/%d}（UTC）")

    metrics = annual.loc[year]
    revenue_column, count_column, average_column = st.columns(3)
    revenue_column.metric("總營收", f"{metrics['總營收']:,.2f}", border=True)
    count_column.metric("訂單數", f"{metrics['訂單數']:,.0f}", border=True)
    average_column.metric("平均每筆訂單營收", f"{metrics['平均每筆訂單營收']:,.2f}", border=True)
    st.caption(
        "營收採已付款且未取消訂單的折扣後商品小計，不含運費。"
        "訂單數包含所有狀態，平均每筆訂單營收為總營收除以訂單數。"
    )

    show_charts(year_orders, year_sales)

    st.subheader("各年度營收與訂單")
    st.dataframe(
        annual.rename_axis("年度").reset_index(),
        hide_index=True,
        column_config={
            "年度": st.column_config.NumberColumn(format="%d"),
            "總營收": st.column_config.NumberColumn(format="%.2f"),
            "訂單數": st.column_config.NumberColumn(format="%d"),
            "平均每筆訂單營收": st.column_config.NumberColumn(format="%.2f"),
        },
    )


def main() -> None:
    st.set_page_config(layout="wide")
    page = st.navigation(
        [
            st.Page(show_overview, title="營收總覽", default=True),
            st.Page(show_membership_prediction, title="銀卡會員預測", url_path="silver-membership"),
            st.Page(show_order_forecast, title="訂單金額預測", url_path="order-forecast"),
        ]
    )
    page.run()


if __name__ == "__main__":
    main()
