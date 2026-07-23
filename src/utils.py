import pickle

FILE_PATH = 'models/flight_price_pipeline.pkl'

def save_model(model, path = FILE_PATH):

    with open(path, "wb") as file:
        pickle.dump(model, file)

@st.cache_resource
def load_model(path = FILE_PATH):
    with open(path, 'rb') as file:
        pipeline = pickle.load(file)

        return pipeline