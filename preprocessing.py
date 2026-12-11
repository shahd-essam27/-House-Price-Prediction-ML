import pandas as pd


def prepare_house_features(
    bedrooms,
    bathrooms,
    sqft_living,
    sqft_lot,
    floors,
    waterfront,
    view,
    condition,
    sqft_basement,
    year_built,
    year_renovated,
    sale_year,
    sale_month,
    city,
    zip_code
):

    if bedrooms <= 0 or bathrooms <= 0:
        raise ValueError(
            "Bedrooms and bathrooms must be positive."
        )

    if sqft_living <= 0 or sqft_lot <= 0:
        raise ValueError(
            "Living and lot areas must be positive."
        )

    if not 0 <= sqft_basement <= sqft_living:
        raise ValueError(
            "Basement area must be between zero and living area."
        )

    if not 0 < floors:
        raise ValueError("Floors must be positive.")

    if year_built > sale_year:
        raise ValueError(
            "Construction year cannot be after the valuation year."
        )

    if year_renovated > sale_year:
        raise ValueError(
            "Renovation year cannot be after the valuation year."
        )

    renovation_unknown = int(
        year_renovated > 0 and
        year_renovated < year_built
    )

    was_renovated = int(
        year_renovated > 0 and
        not renovation_unknown
    )

    years_since_renovation = (
        sale_year - year_renovated
        if was_renovated
        else 0
    )

    features = {
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "sqft_living": sqft_living,
        "sqft_lot": sqft_lot,
        "floors": floors,
        "waterfront": waterfront,
        "view": view,
        "condition": condition,
        "sqft_basement": sqft_basement,
        "city": city,
        "zip_code": str(zip_code),
        "house_age": sale_year - year_built,
        "sale_month": sale_month,
        "renovation_year_unknown": renovation_unknown,
        "was_renovated": was_renovated,
        "years_since_renovation": years_since_renovation,
        "basement_ratio": sqft_basement / sqft_living,
        "area_per_bedroom": sqft_living / bedrooms,
        "bathrooms_per_bedroom": bathrooms / bedrooms
    }

    return pd.DataFrame([features])