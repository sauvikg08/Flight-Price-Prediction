from src.preprocessing import build_preprocessor
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from src.ingestion import load_data
from src.utils import save_model


def build_pipeline():
    pipeline = Pipeline(
        steps=[
            ('preprocessor', build_preprocessor()),
            ('model', RandomForestRegressor(n_estimators = 300, min_samples_split = 5, max_features = 'sqrt', max_depth = 40, random_state=42))
        ]
    )
    X_train, _, y_train, _ = load_data()

    pipeline.fit(X_train, y_train)   

    return pipeline

if __name__ == "__main__":
    pipeline = build_pipeline()
    save_model(
        pipeline,
        "models/flight_price_pipeline.pkl"
    )

    print("Pipeline saved successfully!")

