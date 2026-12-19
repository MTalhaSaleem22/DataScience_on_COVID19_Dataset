import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

st.set_page_config(page_title="COVID-19 Data Analysis", layout="wide")

DATA_FILE = "WHO COVID-19 cases.csv"
NUM_COLS = ["New_cases", "Cumulative_cases", "New_deaths", "Cumulative_deaths"]
OUTLIER_ITERATIONS = 1   # 16 passes shrinks the IQR until almost all data is removed
MAX_TRAIN_ROWS = 20000   # keeps SVR / KNN / boosting fast enough for Streamlit Cloud
MAX_PROFILE_ROWS = 5000  # profiling the full dataset runs out of memory on Streamlit Cloud

st.title("COVID-19 Data Analysis and Prediction with Feature Engineering")
st.write(
    "Use the sidebar to pick a visualization, a country and a model. "
    "The app trains the model on the cleaned WHO data and predicts for your inputs."
)


# ------------------------------------------------------ Data ------------------------------------------------------
@st.cache_data
def load_raw() -> pd.DataFrame:
    # keep_default_na=False: otherwise Namibia's country code "NA" is read as missing
    # and Namibia is silently dropped.
    return pd.read_csv(DATA_FILE, keep_default_na=False, na_values=[""])


@st.cache_data
def wrangle(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()

    df = df.dropna(subset=["Country_code", "WHO_region"])
    df["Date_reported"] = pd.to_datetime(df["Date_reported"], errors="coerce")
    df = df.dropna(subset=["Date_reported"])
    df = df.sort_values(["Country", "Date_reported"])

    for col in ["New_cases", "New_deaths"]:
        df[col] = df[col].fillna(df[col].mean())

    # Outlier removal (IQR). Outliers are set to NaN and filled afterwards.
    for _ in range(OUTLIER_ITERATIONS):
        for col in NUM_COLS:
            q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            iqr = q3 - q1
            outside = (df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)
            df.loc[outside, col] = np.nan

    # Feature engineering
    df["Year"] = df["Date_reported"].dt.year
    df["Month"] = df["Date_reported"].dt.month
    df["Day"] = df["Date_reported"].dt.day
    df["Weekday"] = df["Date_reported"].dt.weekday  # 0 = Monday
    df["Is_weekend"] = (df["Weekday"] >= 5).astype(int)

    for col in ["New_cases", "New_deaths"]:
        df[col] = df[col].fillna(df[col].median())

    # Interpolate within each country, not across countries
    for col in ["Cumulative_cases", "Cumulative_deaths"]:
        df[col] = df.groupby("Country")[col].transform(
            lambda s: s.interpolate(method="linear", limit_direction="both")
        )

    df = df.dropna(subset=NUM_COLS)
    df = df[
        (df["New_cases"] >= 0)
        & (df["New_deaths"] >= 0)
        & (df["Cumulative_cases"] > 0)
        & (df["Cumulative_deaths"] > 0)
    ].copy()
    df["Year"] = df["Year"].astype(int)
    return df


try:
    raw_df = load_raw()
except FileNotFoundError:
    st.error(f"'{DATA_FILE}' was not found. Add it to the repo root next to app.py.")
    st.stop()

df = wrangle(raw_df)
if df.empty:
    st.error("No rows left after cleaning. Check the dataset.")
    st.stop()

country_region = df.drop_duplicates("Country").set_index("Country")["WHO_region"].to_dict()

# ------------------------------------------------------ Sidebar ------------------------------------------------------
st.sidebar.header("Choose Visualization")
visualization = st.sidebar.selectbox(
    "Choose Visualization",
    ["Distribution Plot", "Correlation Heatmap", "Boxplots", "Geographical Plot"],
)

st.sidebar.header("Input Features for Prediction")
years = sorted(df["Year"].unique().tolist())
year = st.sidebar.number_input(
    "Year", min_value=int(years[0]), max_value=int(years[-1]), value=int(years[-1]), step=1
)
month = st.sidebar.selectbox("Month", list(range(1, 13)))

countries = sorted(country_region)
default_idx = countries.index("United States of America") if "United States of America" in countries else 0
country = st.sidebar.selectbox("Country", countries, index=default_idx)
who_region = country_region[country]
st.sidebar.caption(f"WHO region: {who_region}")

task = st.sidebar.radio("Task", ["Regression", "Classification"])

if task == "Regression":
    output_to_predict = st.sidebar.selectbox(
        "Choose what to predict:",
        ["New_deaths using New_cases", "New_cases using New_deaths"],
    )
    if output_to_predict.startswith("New_deaths"):
        input_feature, target_feature = "New_cases", "New_deaths"
    else:
        input_feature, target_feature = "New_deaths", "New_cases"
    severity_threshold = None
else:
    output_to_predict = st.sidebar.selectbox(
        "Choose what to classify:",
        ["Severity_New_deaths using New_cases", "Severity_New_cases using New_deaths"],
    )
    if output_to_predict.startswith("Severity_New_deaths"):
        input_feature, target_feature, base_col = "New_cases", "Severity_New_deaths", "New_deaths"
    else:
        input_feature, target_feature, base_col = "New_deaths", "Severity_New_cases", "New_cases"
    base_max = max(int(df[base_col].max()), 1)
    severity_threshold = st.sidebar.slider(
        f"Severity threshold (severe if {base_col} > threshold)",
        min_value=0,
        max_value=base_max,
        value=min(100, base_max // 2),
        step=max(base_max // 200, 1),
    )

input_max = max(int(df[input_feature].max()), 1)
input_value = st.sidebar.number_input(
    input_feature, min_value=0, max_value=input_max, value=min(100, input_max), step=1
)

model_type = st.sidebar.selectbox(
    "Select Model Type",
    [
        "Linear Regression/Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting",
        "SVR/SVC",
        "K Neighbors",
    ],
)

st.subheader("User Inputs")
st.write(
    pd.DataFrame(
        [
            {
                "Year": year,
                "Month": month,
                "Country": country,
                "WHO region": who_region,
                "Output to Predict": output_to_predict,
                "Task": task,
                "Model Type": model_type,
            }
        ]
    )
)
st.write("---")

# ------------------------------------------------------ EDA report ------------------------------------------------------
st.header("Exploratory Data Analysis")


@st.cache_resource(show_spinner="Building profile report...")
def build_profile_html(raw: pd.DataFrame) -> str:
    # Imported here so a profiling problem cannot take down the whole app.
    from ydata_profiling import ProfileReport

    sample = raw.sample(n=min(len(raw), MAX_PROFILE_ROWS), random_state=42)
    return ProfileReport(sample, minimal=True).to_html()


if st.checkbox(f"Show profile report (random sample of {MAX_PROFILE_ROWS:,} rows)"):
    try:
        components.html(build_profile_html(raw_df), height=800, scrolling=True)
    except Exception as e:  # noqa: BLE001
        st.warning(f"Could not build the profile report: {e}")

st.write("---")

# ------------------------------------------------------ Visualization ------------------------------------------------------
st.header("Before and After Data Wrangling")
st.write("Compare the dataset before and after cleaning.")

if visualization == "Distribution Plot":
    st.subheader("Distribution of Cases: Before and After Cleaning")
    col = st.selectbox("Choose a Column", NUM_COLS)
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=raw_df[col], name="Before Cleaning", marker_color="red"))
    fig.add_trace(go.Histogram(x=df[col], name="After Cleaning", marker_color="green"))
    fig.update_layout(
        title=f"Distribution of {col}: Before vs After Cleaning",
        xaxis=dict(title=col, range=[df[col].min(), df[col].max()]),
        barmode="overlay",
    )
    fig.update_traces(opacity=0.6)
    st.plotly_chart(fig, use_container_width=True)

elif visualization == "Correlation Heatmap":
    st.subheader("Correlation Heatmap: Before and After Cleaning")
    fig_before = px.imshow(
        raw_df[NUM_COLS].corr(), text_auto=".2f", color_continuous_scale="Reds", title="Before Cleaning"
    )
    fig_after = px.imshow(
        df[NUM_COLS].corr(), text_auto=".2f", color_continuous_scale="Greens", title="After Cleaning"
    )
    st.plotly_chart(fig_before, use_container_width=True)
    st.plotly_chart(fig_after, use_container_width=True)

elif visualization == "Boxplots":
    st.subheader("Boxplots: Before and After Cleaning")
    col = st.selectbox("Choose a Column", ["New_cases", "New_deaths"])
    fig = go.Figure()
    fig.add_trace(go.Box(y=raw_df[col], name="Before Cleaning", marker_color="red"))
    fig.add_trace(go.Box(y=df[col], name="After Cleaning", marker_color="green"))
    fig.update_layout(title=f"Boxplot of {col}: Before vs After Cleaning", yaxis_title=col)
    st.plotly_chart(fig, use_container_width=True)

elif visualization == "Geographical Plot":
    st.subheader("Geographical Distribution of Cases")
    # One value per country (total), otherwise the map only draws an arbitrary row per country.
    before_geo = raw_df.groupby("Country", as_index=False)["New_cases"].sum()
    after_geo = df.groupby("Country", as_index=False)["New_cases"].sum()
    fig_before = px.choropleth(
        before_geo, locations="Country", locationmode="country names", color="New_cases",
        title="Before Cleaning - Total New Cases", color_continuous_scale="Reds",
    )
    fig_after = px.choropleth(
        after_geo, locations="Country", locationmode="country names", color="New_cases",
        title="After Cleaning - Total New Cases", color_continuous_scale="Greens",
    )
    st.plotly_chart(fig_before, use_container_width=True)
    st.plotly_chart(fig_after, use_container_width=True)

st.write("---")

# ------------------------------------------------------ Machine learning ------------------------------------------------------
st.header("Machine Learning Section")

REGRESSORS = {
    "Linear Regression/Logistic Regression": lambda: LinearRegression(),
    "Decision Tree": lambda: DecisionTreeRegressor(random_state=42),
    "Random Forest": lambda: RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=42),
    "Gradient Boosting": lambda: GradientBoostingRegressor(random_state=42),
    "SVR/SVC": lambda: SVR(),
    "K Neighbors": lambda: KNeighborsRegressor(),
}
CLASSIFIERS = {
    "Linear Regression/Logistic Regression": lambda: LogisticRegression(max_iter=1000),
    "Decision Tree": lambda: DecisionTreeClassifier(random_state=42),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42),
    "Gradient Boosting": lambda: GradientBoostingClassifier(random_state=42),
    "SVR/SVC": lambda: SVC(),
    "K Neighbors": lambda: KNeighborsClassifier(),
}


@st.cache_resource(show_spinner="Training model...")
def train(_df, task, model_type, input_feature, target_feature, threshold):
    data = _df[["Year", "Month", "Country", "WHO_region", input_feature]].copy()
    if task == "Regression":
        data["target"] = _df[target_feature]
    else:
        base_col = "New_deaths" if target_feature == "Severity_New_deaths" else "New_cases"
        data["target"] = (_df[base_col] > threshold).astype(int)

    if len(data) > MAX_TRAIN_ROWS:
        data = data.sample(MAX_TRAIN_ROWS, random_state=42)

    y = data.pop("target")
    X = data
    if task == "Classification" and y.nunique() < 2:
        return None

    numeric = ["Year", "Month", input_feature]
    categorical = ["Country", "WHO_region"]
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    estimator = (REGRESSORS if task == "Regression" else CLASSIFIERS)[model_type]()
    pipe = Pipeline([("preprocessor", pre), ("model", estimator)])

    stratify = y if task == "Classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    if task == "Regression":
        metrics = {
            "Mean Absolute Error (MAE)": f"{mean_absolute_error(y_test, y_pred):.2f}",
            "Mean Squared Error (MSE)": f"{mean_squared_error(y_test, y_pred):.2f}",
            "R2 Score": f"{r2_score(y_test, y_pred):.2f}",
        }
    else:
        kw = dict(zero_division=0)
        metrics = {
            "Accuracy": f"{accuracy_score(y_test, y_pred):.2%}",
            "Precision": f"{precision_score(y_test, y_pred, **kw):.2%}",
            "Recall": f"{recall_score(y_test, y_pred, **kw):.2%}",
            "F1 Score": f"{f1_score(y_test, y_pred, **kw):.2%}",
        }
    return pipe, metrics


result = train(df, task, model_type, input_feature, target_feature, severity_threshold)

if result is None:
    st.warning(
        "With this severity threshold, all rows fall into one class, so a classifier can't be trained. "
        "Move the threshold slider."
    )
else:
    pipeline, metrics = result
    st.subheader("Model Performance Scores")
    for name, value in metrics.items():
        st.write(f"{name}: {value}")

    input_data = pd.DataFrame(
        {
            "Year": [year],
            "Month": [month],
            "Country": [country],
            "WHO_region": [who_region],
            input_feature: [input_value],
        }
    )
    prediction = pipeline.predict(input_data)[0]

    st.subheader(f"Prediction for {target_feature}")
    if task == "Regression":
        st.write(f"Predicted {target_feature}: {max(prediction, 0):.2f}")
    else:
        st.write(f"Predicted {target_feature}: {'Severe (1)' if prediction == 1 else 'Not severe (0)'}")