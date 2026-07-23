from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer

one_hot_cols = [
    'airline',
    'source_city',
    'destination_city',
    'departure_time',
    'arrival_time',  
]

ordinal_cols = ['class', 'stops']



numeric_cols = [
    'duration',
    'days_left'
]

def build_preprocessor():
    one_hot_encoder = OneHotEncoder(handle_unknown = 'ignore', drop = 'first')
    ordinal_encoder = OrdinalEncoder(categories = [
        ['Economy', 'Business'],
        ['zero','one','two_or_more']],
        handle_unknown = 'use_encoded_value',
        unknown_value = -1)


    preprocessor = ColumnTransformer(
        transformers = [
            (
                'one_hot',
                one_hot_encoder,
                one_hot_cols
            ),
            (
                'ordinal',
                ordinal_encoder,
                ordinal_cols
            ),
            (
                'numeric',
                'passthrough',
                numeric_cols
            )
        ]
    )  
    return preprocessor  
