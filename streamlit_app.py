import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA

from prophet import Prophet

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="RetailPulse AI Dashboard",
    layout="wide"
)

# =====================================================
# TITLE
# =====================================================

st.title("📊 RetailPulse - AI Powered Retail Analytics Dashboard")

st.markdown("""
This dashboard provides:
- Sales Analytics
- Customer Segmentation
- Demand Forecasting
- Inventory Optimization
- Business Insights
""")

# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("Navigation")

page = st.sidebar.selectbox(
    "Select Module",
    [
        "📁 Upload Dataset",
        "📊 Executive Dashboard",
        "📈 Sales Analytics",
        "👥 Customer Segmentation",
        "🔮 Demand Forecasting",
        "📦 Inventory Optimization",
        "🧠 Business Insights",
        "📑 Project Summary"
    ]
)

# =====================================================
# DATA UPLOAD
# =====================================================

if page == "📁 Upload Dataset":

    st.header("Upload Dataset")

    uploaded_file = st.file_uploader(
        "Upload CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        df = pd.read_csv(uploaded_file)

        st.session_state["data"] = df

        st.success("Dataset Uploaded Successfully")

        st.subheader("Dataset Preview")

        st.dataframe(df.head())

# =====================================================
# LOAD DATA
# =====================================================

if "data" in st.session_state:

    df = st.session_state["data"]

    # Date conversion
    df['Order Date'] = pd.to_datetime(
        df['Order Date']
    )

# =====================================================
# EXECUTIVE DASHBOARD
# =====================================================

if page == "📊 Executive Dashboard" and "data" in st.session_state:

    st.header("Executive Dashboard")

    total_sales = df['Sales'].sum()

    total_profit = df['Profit'].sum()

    total_orders = df['Order ID'].nunique()

    total_customers = df['Customer ID'].nunique()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Sales",
        f"${total_sales:,.0f}"
    )

    col2.metric(
        "Total Profit",
        f"${total_profit:,.0f}"
    )

    col3.metric(
        "Total Orders",
        total_orders
    )

    col4.metric(
        "Total Customers",
        total_customers
    )

    # Monthly Sales Trend

    st.subheader("Monthly Sales Trend")

    monthly_sales = (
        df.groupby(
            df['Order Date'].dt.to_period('M')
        )['Sales']
        .sum()
    )

    monthly_sales.index = monthly_sales.index.astype(str)

    fig, ax = plt.subplots(figsize=(12,5))

    monthly_sales.plot(ax=ax)

    ax.set_ylabel("Sales")

    st.pyplot(fig)

# =====================================================
# SALES ANALYTICS
# =====================================================

if page == "📈 Sales Analytics" and "data" in st.session_state:

    st.header("Sales Analytics")

    # Category Sales

    st.subheader("Sales by Category")

    category_sales = (
        df.groupby('Category')['Sales']
        .sum()
        .sort_values(ascending=False)
    )

    fig, ax = plt.subplots(figsize=(10,5))

    category_sales.plot(
        kind='bar',
        ax=ax
    )

    st.pyplot(fig)

    # Region Sales

    st.subheader("Sales by Region")

    region_sales = (
        df.groupby('Region')['Sales']
        .sum()
    )

    fig, ax = plt.subplots(figsize=(10,5))

    region_sales.plot(
        kind='bar',
        ax=ax
    )

    st.pyplot(fig)

    # Correlation Heatmap

    st.subheader("Correlation Heatmap")

    corr = df.corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(10,6))

    sns.heatmap(
        corr,
        annot=True,
        cmap='coolwarm',
        ax=ax
    )

    st.pyplot(fig)

# =====================================================
# CUSTOMER SEGMENTATION
# =====================================================

if page == "👥 Customer Segmentation" and "data" in st.session_state:

    st.header("Customer Segmentation")

    snapshot_date = df['Order Date'].max()

    rfm = df.groupby('Customer ID').agg({
        'Order Date': lambda x:
            (snapshot_date - x.max()).days,
        'Order ID': 'count',
        'Sales': 'sum'
    })

    rfm.columns = [
        'Recency',
        'Frequency',
        'Monetary'
    ]

    st.subheader("RFM Table")

    st.dataframe(rfm.head())

    features = rfm[[
        'Recency',
        'Frequency',
        'Monetary'
    ]]

    scaler = StandardScaler()

    scaled_features = scaler.fit_transform(
        features
    )

    # =================================================
    # KMEANS
    # =================================================

    st.subheader("KMeans Clustering")

    kmeans = KMeans(
        n_clusters=4,
        random_state=42
    )

    rfm['KMeans Cluster'] = (
        kmeans.fit_predict(
            scaled_features
        )
    )

    pca = PCA(n_components=2)

    reduced = pca.fit_transform(
        scaled_features
    )

    fig, ax = plt.subplots(figsize=(10,6))

    sns.scatterplot(
        x=reduced[:,0],
        y=reduced[:,1],
        hue=rfm['KMeans Cluster'],
        palette='deep'
    )

    plt.title("KMeans Clusters")

    st.pyplot(fig)

    # =================================================
    # DBSCAN
    # =================================================

    st.subheader("DBSCAN Clustering")

    dbscan = DBSCAN(
        eps=0.5,
        min_samples=5
    )

    rfm['DBSCAN Cluster'] = (
        dbscan.fit_predict(
            scaled_features
        )
    )

    fig, ax = plt.subplots(figsize=(10,6))

    sns.scatterplot(
        x=reduced[:,0],
        y=reduced[:,1],
        hue=rfm['DBSCAN Cluster'],
        palette='deep'
    )

    plt.title("DBSCAN Clusters")

    st.pyplot(fig)

# =====================================================
# DEMAND FORECASTING
# =====================================================

if page == "🔮 Demand Forecasting" and "data" in st.session_state:

    st.header("Demand Forecasting")

    sales_data = (
        df.groupby('Order Date')['Sales']
        .sum()
        .reset_index()
    )

    sales_data.columns = ['ds', 'y']

    # =================================================
    # PROPHET
    # =================================================

    st.subheader("Prophet Forecasting")

    prophet_model = Prophet()

    prophet_model.fit(sales_data)

    future = prophet_model.make_future_dataframe(
        periods=30
    )

    forecast = prophet_model.predict(future)

    st.dataframe(
        forecast[['ds', 'yhat']].tail()
    )

    fig1 = prophet_model.plot(forecast)

    st.pyplot(fig1)

    # =================================================
    # LSTM
    # =================================================

    st.subheader("LSTM Forecasting")

    scaler = MinMaxScaler()

    scaled_data = scaler.fit_transform(
        sales_data['y'].values.reshape(-1,1)
    )

    X = []
    y = []

    window_size = 30

    for i in range(
        window_size,
        len(scaled_data)
    ):

        X.append(
            scaled_data[i-window_size:i]
        )

        y.append(
            scaled_data[i]
        )

    X = np.array(X)
    y = np.array(y)

    train_size = int(len(X) * 0.8)

    X_train = X[:train_size]
    X_test = X[train_size:]

    y_train = y[:train_size]
    y_test = y[train_size:]

    model = Sequential()

    model.add(
        LSTM(
            50,
            input_shape=(
                X_train.shape[1],
                1
            )
        )
    )

    model.add(Dense(1))

    model.compile(
        optimizer='adam',
        loss='mse'
    )

    model.fit(
        X_train,
        y_train,
        epochs=5,
        batch_size=32,
        verbose=0
    )

    predictions = model.predict(X_test)

    predictions = scaler.inverse_transform(
        predictions
    )

    actual = scaler.inverse_transform(
        y_test
    )

    fig, ax = plt.subplots(figsize=(12,6))

    ax.plot(actual, label='Actual')

    ax.plot(
        predictions,
        label='Predicted'
    )

    ax.legend()

    plt.title("LSTM Forecasting")

    st.pyplot(fig)

# =====================================================
# INVENTORY OPTIMIZATION
# =====================================================

if page == "📦 Inventory Optimization" and "data" in st.session_state:

    st.header("Inventory Optimization")

    avg_daily_sales = (
        df.groupby('Order Date')['Sales']
        .sum()
        .mean()
    )

    lead_time = 7

    safety_stock = (
        1.65 *
        df['Sales'].std() *
        np.sqrt(lead_time)
    )

    reorder_point = (
        avg_daily_sales *
        lead_time
    ) + safety_stock

    st.metric(
        "Recommended Reorder Point",
        round(reorder_point, 2)
    )

    st.metric(
        "Safety Stock",
        round(safety_stock, 2)
    )

# =====================================================
# BUSINESS INSIGHTS
# =====================================================

if page == "🧠 Business Insights" and "data" in st.session_state:

    st.header("Business Insights")

    top_category = (
        df.groupby('Category')['Sales']
        .sum()
        .idxmax()
    )

    top_region = (
        df.groupby('Region')['Sales']
        .sum()
        .idxmax()
    )

    most_profitable = (
        df.groupby('Category')['Profit']
        .sum()
        .idxmax()
    )

    st.success(
        f"Highest Sales Category: {top_category}"
    )

    st.info(
        f"Top Revenue Region: {top_region}"
    )

    st.warning(
        f"Most Profitable Category: {most_profitable}"
    )

    st.markdown("""
    ### Recommendations

    - Increase inventory for high demand products.
    - Focus marketing on high-value customers.
    - Use forecasting for stock planning.
    - Monitor customer churn regularly.
    """)

# =====================================================
# PROJECT SUMMARY
# =====================================================

if page == "📑 Project Summary":

    st.header("Project Summary")

    st.markdown("""
    ### Modules Included

    ✔ Sales Analytics

    ✔ Customer Segmentation

    ✔ KMeans + DBSCAN

    ✔ Prophet Forecasting

    ✔ LSTM Forecasting

    ✔ Inventory Optimization

    ✔ Business Insights

    ### Technologies Used

    - Python
    - Streamlit
    - Pandas
    - Scikit-learn
    - Prophet
    - TensorFlow
    - Matplotlib
    - Seaborn
    """)

    st.success(
        "End-to-End AI Retail Analytics Dashboard Completed"
    )

# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.markdown(
    "Developed using Streamlit, Prophet, TensorFlow, and Scikit-learn"
)