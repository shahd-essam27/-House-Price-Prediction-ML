
from pathlib import Path
import json

import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from preprocessing import prepare_house_features
from prediction import predict_house_price


# ==========================================
# 1. Application Configuration
# ==========================================

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

PURPLE = "#7C3AED"
BLUE = "#3B82F6"
PINK = "#EC4899"

MODEL_COLORS = {
    "Linear Regression": "#A78BFA",
    "Random Forest": "#60A5FA",
    "SVR": "#7C3AED",
    "1D-CNN": "#EC4899",
    "Bayesian Ridge": "#818CF8"
}


# ==========================================
# 2. Load Saved Information
# ==========================================

@st.cache_data
def load_data():

    with open(MODELS_DIR / "metadata.json") as file:
        metadata = json.load(file)

    results = pd.read_csv(
        RESULTS_DIR / "model_results.csv",
        index_col="Model"
    )

    generalization = pd.read_csv(
        RESULTS_DIR / "generalization_results.csv",
        index_col="Model"
    )

    complexity = pd.read_csv(
        RESULTS_DIR / "complexity_results.csv"
    )

    locations = pd.read_csv(
        RESULTS_DIR / "locations.csv",
        dtype={"zip_code": str}
    )

    return (
        metadata,
        results,
        generalization,
        complexity,
        locations
    )


(
    metadata,
    results,
    generalization,
    complexity,
    locations
) = load_data()

DEFAULT_MODEL = metadata["default_model"]

MODELS = [
    "Linear Regression",
    "Random Forest",
    "SVR",
    "1D-CNN",
    "Bayesian Ridge"
]


# ==========================================
# 3. Application Design
# ==========================================

st.markdown(
    """
    <style>

    .hero {
        background: linear-gradient(
            120deg,
            #7C3AED,
            #3B82F6,
            #EC4899
        );
        padding: 35px;
        border-radius: 20px;
        color: white;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        margin-bottom: 8px;
    }

    .hero p {
        color: white;
        font-size: 17px;
    }

    div[data-testid="stMetric"] {
        border: 1px solid #A78BFA;
        border-radius: 15px;
        padding: 18px;
    }

    div.stButton > button,
    div.stFormSubmitButton > button {
        background: linear-gradient(
            90deg,
            #7C3AED,
            #3B82F6,
            #EC4899
        );
        color: white;
        border: none;
        border-radius: 10px;
        font-weight: bold;
        width: 100%;
    }

    .model-description {
        font-size: 13px;
        line-height: 1.8;
        opacity: 0.85;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==========================================
# 4. Navigation
# ==========================================

with st.sidebar:

    st.title("🏠 House Pricing")

    st.caption("Machine Learning Project")

    page = st.radio(
        "Navigation",
        [
            "House Price Prediction",
            "Model Comparison"
        ]
    )

    st.divider()

    st.markdown("### Recommended Model")

    st.success(DEFAULT_MODEL)

    st.caption(
        "Selected based on prediction performance "
        "and generalization."
    )

    st.divider()

    st.markdown("### Project Information")

    st.write("Models: 5")
    st.write("Country: USA")
    st.write("State: Washington")
    st.write("Dataset year: 2014")
    st.write("Currency: USD")

    st.caption(
        "Estimates represent historical house prices, "
        "not current market valuations."
    )


# ==========================================
# 5. Visualization Functions
# ==========================================

def show_metric_comparison(
    metric,
    higher_is_better,
    explanation,
    unit=""
):

    values = results[metric]

    ordered = values.sort_values(
        ascending=not higher_is_better
    )

    best_model = ordered.index[0]
    best_value = ordered.iloc[0]

    st.subheader(metric)

    st.caption(explanation)

    fig, ax = plt.subplots(figsize=(9, 4))

    colors = [
        MODEL_COLORS.get(model, PURPLE)
        for model in ordered.index
    ]

    bars = ax.barh(
        ordered.index,
        ordered.values,
        color=colors
    )

    ax.invert_yaxis()

    ax.set_xlabel(metric)

    ax.grid(
        axis="x",
        alpha=0.2
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    labels = [
        f"{value:,.4f}".rstrip("0").rstrip(".") + unit
        for value in ordered.values
    ]

    ax.bar_label(
        bars,
        labels=labels,
        padding=5,
        fontsize=9
    )

    ax.margins(x=0.25)

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    direction = (
        "highest" if higher_is_better
        else "lowest"
    )

    st.success(
        f"🏆 Best Model: {best_model} — "
        f"{best_value:,.4f} {unit}. "
        f"It achieved the {direction} {metric}."
    )


# ==========================================
# 6. Page 1 — House Price Prediction
# ==========================================

if page == "House Price Prediction":

    st.markdown(
        """
        <div class="hero">
            <h1>House Price Prediction</h1>
            <p>
                Estimate residential property prices
                using five machine learning models.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.info(
        "This application uses previously trained models. "
        "No model training or hyperparameter tuning "
        "is performed during prediction."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Available Models",
        len(MODELS)
    )

    col2.metric(
        "Recommended Model",
        DEFAULT_MODEL
    )

    col3.metric(
        "Recommended Model R²",
        f"{results.loc[DEFAULT_MODEL, 'R²']:.4f}"
    )

    st.divider()

    st.header("Enter Property Details")

    selected_model = st.selectbox(
        "Select Prediction Model",
        MODELS,
        index=MODELS.index(DEFAULT_MODEL)
    )

    if selected_model == DEFAULT_MODEL:

        st.caption(
            "Recommended: lowest testing MAE "
            "and strong generalization."
        )

    # Location selection is outside the form
    # so ZIP codes update when the city changes.

   
    st.subheader("Location")

    # Country and state
    col1, col2 = st.columns(2)

    with col1:
        country = st.selectbox(
            "Country",
            ["United States (USA)"],
            disabled=True
        )

    with col2:
        state = st.selectbox(
            "State",
            ["Washington (WA)"],
            disabled=True
        )

    # User independently selects the city
    city = st.selectbox(
        "City",
        sorted(locations["city"].dropna().unique()),
        index=None,
        placeholder="Search or select your city"
    )

    # Choose the location search method
    location_method = st.radio(
        "Search Location By",
        ["Street Address", "ZIP Code"],
        horizontal=True
    )

    street = None
    zip_code = None

    if city is not None:

        city_locations = locations[
            locations["city"] == city
        ]

        col1, col2 = st.columns(2)

        # Search using street address
        if location_method == "Street Address":

            with col1:

                street = st.selectbox(
                    "Street Address",
                    sorted(
                        city_locations["street"]
                        .dropna()
                        .unique()
                    ),
                    index=None,
                    placeholder="Search your street address",
                    key=f"street_search_{city}"
                )

            if street is not None:

                matching_zips = sorted(
                    city_locations.loc[
                        city_locations["street"] == street,
                        "zip_code"
                    ].dropna().unique()
                )

                with col2:

                    zip_code = st.selectbox(
                        "ZIP Code",
                        matching_zips,
                        index=0 if len(matching_zips) == 1 else None,
                        placeholder="Select ZIP code",
                        key=f"matched_zip_{city}_{street}"
                    )

        # Search using ZIP code
        else:

            with col1:

                zip_code = st.selectbox(
                    "ZIP Code",
                    sorted(
                        city_locations["zip_code"]
                        .dropna()
                        .unique()
                    ),
                    index=None,
                    placeholder="Search ZIP code",
                    key=f"zip_search_{city}"
                )

            if zip_code is not None:

                matching_streets = sorted(
                    city_locations.loc[
                        city_locations["zip_code"] == zip_code,
                        "street"
                    ].dropna().unique()
                )

                with col2:

                    street = st.selectbox(
                        "Street Address (Optional)",
                        matching_streets,
                        index=None,
                        placeholder="Search your street address",
                        key=f"matched_street_{city}_{zip_code}"
                    )

    else:

        st.info("Please select your city first.")

    st.caption(
        "Supported locations: Washington State, USA. "
        "Street addresses are used for location identification "
        "and do not directly affect predictions."
    )

    
    with st.form("house_form"):

        st.subheader("Property Characteristics")

        col1, col2, col3 = st.columns(3)

        with col1:

            bedrooms = st.number_input(
                "Number of Bedrooms",
                min_value=1,
                value=3,
                step=1
            )

            bathrooms = st.number_input(
                "Number of Bathrooms",
                min_value=0.5,
                value=2.0,
                step=0.25
            )

            floors = st.number_input(
                "Number of Floors",
                min_value=1.0,
                value=1.0,
                step=0.5
            )

        with col2:

            sqft_living = st.number_input(
                "Living Area (sqft)",
                min_value=1,
                value=1800,
                step=50
            )

            sqft_lot = st.number_input(
                "Lot Area (sqft)",
                min_value=1,
                value=5000,
                step=50
            )

            sqft_basement = st.number_input(
                "Basement Area (sqft)",
                min_value=0,
                value=0,
                step=50
            )

        with col3:

            condition = st.selectbox(
                "Property Condition",
                [1, 2, 3, 4, 5],
                index=2,
                format_func=lambda x: {
                    1: "1 — Poor",
                    2: "2 — Fair",
                    3: "3 — Average",
                    4: "4 — Good",
                    5: "5 — Excellent"
                }[x]
            )

            view = st.selectbox(
                "View Rating",
                [0, 1, 2, 3, 4],
                format_func=lambda x: {
                    0: "0 — None",
                    1: "1 — Fair",
                    2: "2 — Average",
                    3: "3 — Good",
                    4: "4 — Excellent"
                }[x]
            )

            waterfront = st.selectbox(
                "Waterfront",
                [0, 1],
                format_func=lambda x: (
                    "Yes" if x == 1 else "No"
                )
            )

        st.subheader("Construction and Sale Information")

        col1, col2, col3 = st.columns(3)

        with col1:

            year_built = st.number_input(
                "Construction Year",
                min_value=1800,
                max_value=2014,
                value=1990,
                step=1
            )

        with col2:

            year_renovated = st.number_input(
                "Renovation Year",
                min_value=0,
                max_value=2014,
                value=0,
                step=1,
                help="Enter 0 if no renovation is recorded."
            )

        with col3:

            sale_month = st.selectbox(
                "Sale Month",
                [5, 6, 7],
                format_func=lambda x: {
                    5: "May",
                    6: "June",
                    7: "July"
                }[x]
            )

        sale_year = 2014

        submitted = st.form_submit_button(
            "Predict House Price"
        )

    # --------------------------------------
    # Perform Prediction
    # --------------------------------------

    if submitted:

        try:
            if city is None or zip_code is None:
                raise ValueError(
                    "Please select a valid city and ZIP code."
                )

            if sqft_basement > sqft_living:
                raise ValueError(
                    "Basement area cannot exceed living area."
                )

            if sqft_basement > sqft_living:
                raise ValueError(
                    "Basement area cannot exceed living area."
                )

            if (
                year_renovated != 0
                and year_renovated < year_built
            ):
                raise ValueError(
                    "Renovation year cannot be earlier "
                    "than construction year."
                )

            features = prepare_house_features(
                bedrooms=bedrooms,
                bathrooms=bathrooms,
                sqft_living=sqft_living,
                sqft_lot=sqft_lot,
                floors=floors,
                waterfront=waterfront,
                view=view,
                condition=condition,
                sqft_basement=sqft_basement,
                year_built=year_built,
                year_renovated=year_renovated,
                sale_year=sale_year,
                sale_month=sale_month,
                city=city,
                zip_code=zip_code
            )

            with st.spinner("Estimating property price..."):

                prediction = predict_house_price(
                    features,
                    selected_model
                )

            st.header("Prediction Result")

            st.metric(
                "Estimated House Price",
                f"${prediction['predicted_price']:,.2f}"
            )

            st.write(
                f"**Model used:** {selected_model}"
            )
            address = ", ".join(
                str(part) for part in [
                    street,
                    city,
                    state,
                    zip_code,
                    country
                ]
                if part
            )

            st.write(
                f"**Property Location:** {address}"
            )

            st.caption(
                "Estimated price under the historical "
                "conditions represented in the 2014 dataset."
            )

            if prediction["predicted_price"] <= 0:

                st.warning(
                    "The model produced a non-positive estimate. "
                    "This prediction is not reliable."
                )

            # Bayesian Ridge prediction interval

            if selected_model == "Bayesian Ridge":

                st.subheader("95% Prediction Interval")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Lower Estimated Price",
                    f"${prediction['lower_bound']:,.2f}"
                )

                col2.metric(
                    "Upper Estimated Price",
                    f"${prediction['upper_bound']:,.2f}"
                )

                st.caption(
                    "This interval represents estimated "
                    "prediction uncertainty."
                )

            with st.expander("Selected Model Performance"):

                selected_results = results.loc[
                    selected_model
                ]

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "R²",
                    f"{selected_results['R²']:.4f}"
                )

                col2.metric(
                    "MAE",
                    f"${selected_results['MAE']:,.2f}"
                )

                col3.metric(
                    "MAPE",
                    f"{selected_results['MAPE (%)']:.2f}%"
                )

        except Exception as error:

            st.error(f"Prediction failed: {error}")

    st.divider()

    # --------------------------------------
    # Small Model Descriptions
    # --------------------------------------

    st.markdown("#### Models Used in This Application")

    st.markdown(
        """
        <div class="model-description">

        <p>
        <b>Linear Regression:</b>
        Estimates house prices using a linear relationship
        between property characteristics and the target price.
        </p>

        <p>
        <b>Random Forest:</b>
        Combines multiple decision trees to capture complex
        relationships between property features.
        </p>

        <p>
        <b>Support Vector Regression (SVR):</b>
        Uses a kernel-based regression approach to capture
        nonlinear relationships while controlling error.
        </p>

        <p>
        <b>1D Convolutional Neural Network (1D-CNN):</b>
        Uses convolutional layers to learn patterns
        from the transformed property features.
        </p>

        <p>
        <b>Bayesian Ridge Regression:</b>
        Uses probabilistic regularized linear regression
        to estimate prices and prediction uncertainty.
        </p>

        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# 7. Page 2 — Model Comparison
# ==========================================

elif page == "Model Comparison":

    st.markdown(
        """
        <div class="hero">
            <h1>Model Performance Comparison</h1>
            <p>
                Compare accuracy, generalization,
                computational efficiency and complexity.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # --------------------------------------
    # Recommended Model
    # --------------------------------------

    st.header("Recommended Model — SVR")

    svr = results.loc["SVR"]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "MAE",
        f"${svr['MAE']:,.2f}"
    )

    col2.metric(
        "R²",
        f"{svr['R²']:.4f}"
    )

    col3.metric(
        "Within 10%",
        f"{svr['Within 10%']:.2f}%"
    )

    col4.metric(
        "Within 20%",
        f"{svr['Within 20%']:.2f}%"
    )

    st.markdown(
        """
        SVR was selected as the default model because:

        - It achieved the lowest Mean Absolute Error.
        - It achieved the highest percentage of predictions
          within 10% and 20% of the actual prices.
        - It achieved the highest reported validation R².
        - Its training and testing performance were close.
        - It provided a strong balance between accuracy
          and generalization.

        Although 1D-CNN achieved a higher testing R²
        and lower RMSE, SVR performed better according
        to our primary selection metric, MAE.
        """
    )

    st.success(
        "Overall recommended model: Support Vector Regression"
    )

    st.divider()

    # --------------------------------------
    # Full Results Table
    # --------------------------------------

    st.header("Complete Model Performance Table")

    st.dataframe(
        results.sort_values("MAE").round(4),
        use_container_width=True
    )

    st.caption(
        "MAE, RMSE and MAPE are minimized. "
        "R² and percentage-based accuracy are maximized."
    )

    # --------------------------------------
    # Accuracy Comparison
    # --------------------------------------

    st.header("Prediction Performance")

    metrics = [
        (
            "MAE",
            False,
            "Average absolute difference between "
            "actual and predicted prices. Lower is better.",
            ""
        ),
        (
            "MSE",
            False,
            "Average squared prediction error. "
            "Lower is better.",
            ""
        ),
        (
            "RMSE",
            False,
            "Penalizes large prediction errors more heavily. "
            "Lower is better.",
            ""
        ),
        (
            "R²",
            True,
            "Measures explained variation in house prices. "
            "Higher is better.",
            ""
        ),
        (
            "MAPE (%)",
            False,
            "Average absolute percentage error. "
            "Lower is better.",
            "%"
        ),
        (
            "Within 10%",
            True,
            "Percentage of predictions within 10% "
            "of actual prices. Higher is better.",
            "%"
        ),
        (
            "Within 20%",
            True,
            "Percentage of predictions within 20% "
            "of actual prices. Higher is better.",
            "%"
        )
    ]

    for metric, higher, description, unit in metrics:

        if metric in results.columns:

            with st.expander(
                f"Compare {metric}",
                expanded=(metric == "MAE")
            ):

                show_metric_comparison(
                    metric,
                    higher,
                    description,
                    unit
                )

    st.divider()

    # --------------------------------------
    # Generalization and Overfitting
    # --------------------------------------

    st.header("Generalization and Overfitting")

    st.dataframe(
        generalization.round(4),
        use_container_width=True
    )

    fig, ax = plt.subplots(figsize=(11, 5))

    generalization[
        [
            "Training R²",
            "Validation R²",
            "Testing R²"
        ]
    ].plot(
        kind="bar",
        color=[PURPLE, BLUE, PINK],
        ax=ax,
        width=0.75
    )

    ax.set_ylabel("R² Score")

    ax.set_xlabel("Model")

    ax.set_title(
        "Training, Validation and Testing Performance"
    )

    ax.tick_params(axis="x", rotation=15)

    ax.grid(axis="y", alpha=0.2)

    ax.set_axisbelow(True)

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    best_validation = generalization[
        "Validation R²"
    ].idxmax()

    best_testing = generalization[
        "Testing R²"
    ].idxmax()

    smallest_gap = generalization[
        "Train-Test Gap"
    ].abs().idxmin()

    st.success(
        f"🏆 Highest Validation R²: {best_validation}"
    )

    st.success(
        f"🏆 Highest Testing R²: {best_testing}"
    )

    st.success(
        f"🏆 Smallest Absolute Train-Test R² Gap: "
        f"{smallest_gap}"
    )

    st.warning(
        "Random Forest shows the strongest evidence "
        "of overfitting because its training R² is "
        "substantially higher than its validation "
        "and testing R²."
    )

    st.info(
        "SVR shows consistently strong performance "
        "across training, validation and testing."
    )

    st.caption(
        "A small train-test gap alone does not prove "
        "that a model generalizes well. Validation "
        "protocols also differ: CNN used a grouped "
        "validation split, while the classical models "
        "used grouped cross-validation."
    )

    st.divider()

    # --------------------------------------
    # Execution Time Comparison
    # --------------------------------------

    st.header("Computational Efficiency")

    with st.expander(
        "Training Time Comparison",
        expanded=True
    ):

        show_metric_comparison(
            "Training Time",
            False,
            "Recorded time required to train each "
            "model using its selected configuration.",
            " s"
        )

    with st.expander("Prediction Time Comparison"):

        show_metric_comparison(
            "Prediction Time",
            False,
            "Recorded time required to generate "
            "predictions on the testing dataset.",
            " s"
        )

    st.caption(
        "These times represent measurements from the "
        "notebook environment, not live application "
        "response times. Timing scope differs slightly "
        "between model implementations."
    )

    st.divider()

    # --------------------------------------
    # Model Complexity
    # --------------------------------------

    st.header("Model Complexity")

    st.dataframe(
        complexity,
        hide_index=True,
        use_container_width=True
    )

    st.markdown(
        """
        Different algorithms use different
        representations of complexity:

        - Linear Regression: input coefficients.
        - Random Forest: total decision tree nodes.
        - SVR: support vectors.
        - 1D-CNN: neural network parameters.
        - Bayesian Ridge: input coefficients.
        """
    )

    st.info(
        "Linear Regression and Bayesian Ridge have "
        "the same number of input coefficients. "
        "However, there is no universally best model "
        "based on these complexity counts because "
        "the measurements represent different quantities."
    )

    st.divider()

    # --------------------------------------
    # Prediction Uncertainty
    # --------------------------------------

    st.header("Bayesian Prediction Uncertainty")

    col1, col2 = st.columns(2)

    col1.metric(
        "Prediction Interval Coverage",
        f"{metadata['interval_coverage']:.2f}%"
    )

    col2.metric(
        "Average Interval Width",
        f"${metadata['average_interval_width']:,.2f}"
    )

    st.markdown(
        """
        Bayesian Ridge provides prediction intervals
        in addition to point estimates.

        Its observed interval coverage is close to
        the nominal 95% level. However, the average
        interval width is relatively large, indicating
        considerable prediction uncertainty.
        """
    )

    st.divider()

    # --------------------------------------
    # Evaluation Metrics Explanation
    # --------------------------------------

    st.header("Understanding the Evaluation Metrics")

    metric_definitions = pd.DataFrame(
        [
            ["MAE", "0 to infinity", "Lower", "0"],
            ["MSE", "0 to infinity", "Lower", "0"],
            ["RMSE", "0 to infinity", "Lower", "0"],
            ["R²", "Negative infinity to 1", "Higher", "1"],
            ["MAPE", "0% to infinity", "Lower", "0%"],
            ["Within 10%", "0% to 100%", "Higher", "100%"],
            ["Within 20%", "0% to 100%", "Higher", "100%"],
            ["Training Time", "0 to infinity", "Lower", "Near 0"],
            ["Prediction Time", "0 to infinity", "Lower", "Near 0"]
        ],
        columns=[
            "Metric",
            "Possible Range",
            "Better Direction",
            "Ideal Value"
        ]
    )

    st.dataframe(
        metric_definitions,
        hide_index=True,
        use_container_width=True
    )

    st.divider()

    # --------------------------------------
    # Project Information and Limitations
    # --------------------------------------

    st.header("About the Project")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Cleaned Dataset",
        metadata["cleaned_records"]
    )

    col2.metric(
        "Training Records",
        metadata["training_records"]
    )

    col3.metric(
        "Testing Records",
        metadata["testing_records"]
    )

    st.markdown(
        """
        The objective of this project is to predict
        residential house prices and compare five
        machine learning approaches.

        **Methodology**

        - Data cleaning and outlier removal.
        - Feature engineering.
        - Property-based grouped train-test splitting.
        - Hyperparameter optimization.
        - Model evaluation and generalization analysis.
        - Deployment using previously trained models.

        **Limitations**

        - The dataset represents historical sales in 2014.
        - Predictions should not be treated as current
          real estate valuations.
        - Results apply to the cleaned dataset and its
          represented property characteristics.
        - Properties above the cleaning threshold of
          $1,000 per square foot were excluded.
        - Dataset filtering was refined during development,
          so the final test comparison is exploratory.
        """
    )


# ==========================================
# 8. Footer
# ==========================================

st.divider()

st.caption(
    "House Price Prediction | "
    "Machine Learning Comparative Study | "
    "University Project"
)
