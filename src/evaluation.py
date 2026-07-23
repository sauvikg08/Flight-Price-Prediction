from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np
from src.ingestion import load_data
from src.utils import load_model

def evaluate_model():
    _,X_test, _, y_test = load_data()

    file = 'models/flight_price_pipeline.pkl'

    pipeline = load_model(file)

    y_pred = pipeline.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    return rmse, mae, r2

if __name__ == "__main__":
    rmse, mae, r2 = evaluate_model()
    print(f"RMSE : {rmse:.2f}")
    print(f"MAE  : {mae:.2f}")
    print(f"R²   : {r2:.4f}")