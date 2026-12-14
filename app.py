# Front end (Streamlit) for the four ML projects
# Run with:  streamlit run app.py
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, roc_auc_score

st.set_page_config(page_title="ML Dashboard", page_icon="📊", layout="wide")


def predict_row(model, columns, row, text_cols):
    """Turn the form inputs into the same 0/1 columns used in training."""
    X = pd.get_dummies(pd.DataFrame([row]), columns=text_cols)
    return model.predict(X.reindex(columns=columns, fill_value=0))[0]


# ---------------------------------------------------------------- 1. FRAUD
@st.cache_resource
def train_fraud():
    df = pd.read_excel("Ecommerce_Dataset_csv.xlsx")
    df = df.drop_duplicates(subset="TransactionID").dropna(subset=["IsFraud"])
    df["IsFraud"] = df["IsFraud"].map({"No": 0, "Yes": 1, "Yess": 1})
    df["Amount"] = df["Amount"].astype(str).str.replace(",", "").str.extract(r"(-?\d+\.?\d*)")[0].astype(float)
    df["Amount"] = df["Amount"].fillna(df["Amount"].median())
    df["Currency"] = df["Currency"].str.strip().str.upper().str[:3]
    df["TransactionType"] = df["TransactionType"].str.strip().str.capitalize()
    df["ExchangeRate"] = df["ExchangeRate"].fillna(df["ExchangeRate"].median())
    df["AmountINR"] = df["Amount"] * df["ExchangeRate"]
    df["Month"] = df["Date"].dt.month
    df["DayOfWeek"] = df["Date"].dt.dayofweek
    text_cols = ["TransactionType", "Currency", "Merchant", "Category", "Country", "City"]
    X = pd.get_dummies(df[["Amount", "AmountINR", "Month", "DayOfWeek"] + text_cols], columns=text_cols)
    y = df["IsFraud"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    model.fit(X_tr, y_tr)
    auc = roc_auc_score(y_te, model.predict_proba(X_te)[:, 1])
    options = {c: sorted(df[c].dropna().unique()) for c in text_cols}
    return model, list(X.columns), text_cols, options, auc, df


def page_fraud():
    st.header("🕵️ Fraud Detection")
    model, cols, text_cols, opt, auc, df = train_fraud()
    st.caption(f"Model: Logistic Regression | ROC-AUC = {auc:.2f} (0.5 = random guessing)")
    st.warning("Only about 1% of transactions are fraud and the model is weak. "
               "Treat the result as a demo, not a real decision.")
    c1, c2, c3 = st.columns(3)
    amount = c1.number_input("Amount", min_value=0.0, value=100.0)
    rate = c1.number_input("Exchange rate", min_value=0.0, value=1.0)
    ttype = c1.selectbox("Transaction type", opt["TransactionType"])
    currency = c2.selectbox("Currency", opt["Currency"])
    merchant = c2.selectbox("Merchant", opt["Merchant"])
    category = c2.selectbox("Category", opt["Category"])
    country = c3.selectbox("Country", opt["Country"])
    city = c3.selectbox("City", opt["City"])
    date = c3.date_input("Date")
    if st.button("Check transaction"):
        row = {"Amount": amount, "AmountINR": amount * rate, "Month": date.month,
               "DayOfWeek": date.weekday(), "TransactionType": ttype, "Currency": currency,
               "Merchant": merchant, "Category": category, "Country": country, "City": city}
        X = pd.get_dummies(pd.DataFrame([row]), columns=text_cols).reindex(columns=cols, fill_value=0)
        prob = model.predict_proba(X)[0, 1]
        st.metric("Fraud probability", f"{prob:.1%}")
        st.error("⚠️ Flagged as possible fraud") if prob >= 0.5 else st.success("✅ Looks normal")
    with st.expander("Show data"):
        st.dataframe(df.head(50).astype(str))


# ------------------------------------------------- 2. PRODUCT SALES INCREASE
@st.cache_resource
def train_amazon():
    df = pd.read_csv("Amazon.csv")
    df["Order Date"] = pd.to_datetime(df["Order Date"])
    df = df[~df["OrderStatus"].isin(["Cancelled", "Returned"])]
    df["Month"] = df["Order Date"].dt.to_period("M")
    monthly = df.pivot_table(index="Month", columns="Product Name", values="Quantity",
                             aggfunc="sum", fill_value=0)
    data = pd.DataFrame({
        "this_month": monthly.stack(), "last_month": monthly.shift(1).stack(),
        "two_months_ago": monthly.shift(2).stack(), "avg_3": monthly.rolling(3).mean().stack(),
        "avg_12": monthly.rolling(12).mean().stack()}).dropna()
    data["month_no"] = data.index.get_level_values("Month").month
    features = list(data.columns)
    future = (monthly.shift(-1) + monthly.shift(-2) + monthly.shift(-3)) / 3
    data["future_avg"] = future.stack()
    data = data.dropna(subset=["future_avg"])
    data["Increase"] = (data["future_avg"] > data["avg_3"]).astype(int)

    month = data.index.get_level_values("Month")
    train, test = data[month <= pd.Period("2023-09", "M")], data[month >= pd.Period("2023-12", "M")]
    clf = RandomForestClassifier(max_depth=5, random_state=42).fit(train[features], train["Increase"])
    acc = accuracy_score(test["Increase"], clf.predict(test[features]))
    clf = RandomForestClassifier(max_depth=5, random_state=42).fit(data[features], data["Increase"])
    reg = RandomForestRegressor(max_depth=5, random_state=42).fit(data[features], data["future_avg"])

    latest = pd.DataFrame({
        "this_month": monthly.iloc[-1], "last_month": monthly.iloc[-2],
        "two_months_ago": monthly.iloc[-3], "avg_3": monthly.iloc[-3:].mean(),
        "avg_12": monthly.iloc[-12:].mean(), "month_no": monthly.index[-1].month})[features]
    result = pd.DataFrame({"Recent avg units": latest["avg_3"].round(1),
                           "Predicted avg units (next 3 months)": reg.predict(latest).round(1),
                           "Probability of increase": clf.predict_proba(latest)[:, 1].round(2)})
    result = result.sort_values("Probability of increase", ascending=False)
    monthly.index = monthly.index.astype(str)
    return result, monthly, acc


def page_amazon():
    st.header("📦 Which products will sell more?")
    result, monthly, acc = train_amazon()
    st.caption(f"Model: Random Forest | Test accuracy = {acc:.1%} (a coin flip would be about 50%)")
    product = st.selectbox("Choose a product", list(result.index))
    row = result.loc[product]
    c1, c2, c3 = st.columns(3)
    c1.metric("Recent avg units / month", row["Recent avg units"])
    c2.metric("Predicted next 3 months", row["Predicted avg units (next 3 months)"])
    c3.metric("Probability of increase", f"{row['Probability of increase']:.0%}")
    st.line_chart(monthly[product])
    st.subheader("Top 10 products likely to increase")
    st.dataframe(result.head(10))


# ------------------------------------------------------ 3. ORDER TOTAL PRICE
@st.cache_resource
def train_price():
    df = pd.read_excel("Product-Sales-Region.xlsx", sheet_name="Sheet1")
    df = df.rename(columns={"Date.1": "Region", "Date.2": "Product", "Date.3": "Quantity",
                            "Date.4": "UnitPrice", "Date.5": "StoreLocation"})
    text_cols = ["Region", "Product", "CustomerType"]
    X = pd.get_dummies(df[["Quantity", "UnitPrice", "Discount"] + text_cols], columns=text_cols)
    y = df["TotalPrice"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    model = make_pipeline(StandardScaler(), SVR(C=10000)).fit(X_tr, y_tr)
    pred = model.predict(X_te)
    options = {c: sorted(df[c].dropna().unique()) for c in text_cols}
    return model, list(X.columns), text_cols, options, mean_absolute_error(y_te, pred), r2_score(y_te, pred), df


def page_price():
    st.header("💰 Order Total Price Prediction")
    model, cols, text_cols, opt, mae, r2, df = train_price()
    st.caption(f"Model: SVM (SVR) | MAE = {mae:.1f} | R² = {r2:.3f}")
    c1, c2 = st.columns(2)
    qty = c1.number_input("Quantity", min_value=1, value=10)
    price = c1.number_input("Unit price", min_value=0.0, value=100.0)
    disc = c1.slider("Discount", 0.0, 0.5, 0.1, 0.01)
    region = c2.selectbox("Region", opt["Region"])
    product = c2.selectbox("Product", opt["Product"])
    cust = c2.selectbox("Customer type", opt["CustomerType"])
    if st.button("Predict total price"):
        row = {"Quantity": qty, "UnitPrice": price, "Discount": disc,
               "Region": region, "Product": product, "CustomerType": cust}
        st.metric("Predicted total price", f"{predict_row(model, cols, row, text_cols):,.2f}")
        st.caption(f"Exact formula for comparison: {qty * price * (1 - disc):,.2f}")
    with st.expander("Show data"):
        st.dataframe(df.head(50))


# ----------------------------------------------------------- 4. ONLINE SALES
@st.cache_resource
def train_online():
    df = pd.read_csv("onlinesales.csv").drop(columns=["Unnamed: 17", "Unnamed: 18"])
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    df["Discount"] = df["Discount"].clip(0, 1)
    df["ShippingCost"] = df["ShippingCost"].fillna(df["ShippingCost"].median())
    df["Payment Method"] = df["Payment Method"].replace("paypall", "PayPal")
    df["WarehouseLocation"] = df["WarehouseLocation"].fillna("Unknown")
    df["Sales"] = df["Quantity"] * df["UnitPrice"] * (1 - df["Discount"])
    df["Month"] = pd.to_datetime(df["InvoiceDate"], format="%m/%d/%Y %H:%M").dt.month
    text_cols = ["Description", "Country", "Payment Method", "Category",
                 "SalesChannel", "ShipmentProvider", "WarehouseLocation", "OrderPriority"]
    X = pd.get_dummies(df[["Quantity", "UnitPrice", "Discount", "ShippingCost", "Month"] + text_cols],
                       columns=text_cols)
    y = df["Sales"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1).fit(X_tr, y_tr)
    pred = model.predict(X_te)
    options = {c: sorted(df[c].dropna().unique()) for c in text_cols}
    return model, list(X.columns), text_cols, options, mean_absolute_error(y_te, pred), r2_score(y_te, pred), df


def page_online():
    st.header("🛒 Online Sales Prediction")
    model, cols, text_cols, opt, mae, r2, df = train_online()
    st.caption(f"Model: Random Forest | MAE = {mae:.1f} | R² = {r2:.3f}")
    c1, c2, c3 = st.columns(3)
    qty = c1.number_input("Quantity", min_value=1, value=10)
    price = c1.number_input("Unit price", min_value=0.01, value=50.0)
    disc = c1.slider("Discount", 0.0, 1.0, 0.2, 0.01)
    ship = c1.number_input("Shipping cost", min_value=0.0, value=15.0)
    month = c1.slider("Month", 1, 12, 6)
    desc = c2.selectbox("Product", opt["Description"])
    category = c2.selectbox("Category", opt["Category"])
    channel = c2.selectbox("Sales channel", opt["SalesChannel"])
    priority = c2.selectbox("Order priority", opt["OrderPriority"])
    country = c3.selectbox("Country", opt["Country"])
    payment = c3.selectbox("Payment method", opt["Payment Method"])
    provider = c3.selectbox("Shipment provider", opt["ShipmentProvider"])
    warehouse = c3.selectbox("Warehouse", opt["WarehouseLocation"])
    if st.button("Predict sales"):
        row = {"Quantity": qty, "UnitPrice": price, "Discount": disc, "ShippingCost": ship,
               "Month": month, "Description": desc, "Country": country, "Payment Method": payment,
               "Category": category, "SalesChannel": channel, "ShipmentProvider": provider,
               "WarehouseLocation": warehouse, "OrderPriority": priority}
        st.metric("Predicted sales value", f"{predict_row(model, cols, row, text_cols):,.2f}")
        st.caption(f"Exact formula for comparison: {qty * price * (1 - disc):,.2f}")
    with st.expander("Show data"):
        st.dataframe(df.head(50))


# -------------------------------------------------------------------- MENU
st.sidebar.title("📊 ML Dashboard")
page = st.sidebar.radio("Choose a project", [
    "Fraud Detection", "Product Sales Increase", "Order Price Prediction", "Online Sales Prediction"])
st.sidebar.info("Keep all dataset files in the same folder as app.py")

{"Fraud Detection": page_fraud, "Product Sales Increase": page_amazon,
 "Order Price Prediction": page_price, "Online Sales Prediction": page_online}[page]()
