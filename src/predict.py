from src.utils import load_model

def predict_price(df):
    pipeline  = load_model()
    prediction = pipeline.predict(df)
    return prediction