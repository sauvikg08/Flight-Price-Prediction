# Flight Price Prediction

Airline ticket prices are influenced by a combination of factors such as the airline, travel route, cabin class, flight duration, number of stops, and the time remaining before departure. The complex interactions between these variables make flight pricing a suitable regression problem for machine learning.

This project develops an end-to-end machine learning pipeline to predict airline ticket prices from historical flight data. It covers the complete workflow, including exploratory data analysis, feature engineering, preprocessing using Scikit-learn Pipelines, model comparison, hyperparameter tuning, and deployment through a Streamlit web application.

The primary objective of the project is to demonstrate a production-style machine learning workflow, emphasizing modular code organization, reproducible preprocessing, and deployment-ready inference.

## Project Overview

* Predict airline ticket prices from structured flight information.
* Perform exploratory data analysis to understand pricing patterns.
* Engineer features and build reusable preprocessing pipelines.
* Compare multiple regression models using cross-validation.
* Optimize the best-performing model through hyperparameter tuning.
* Deploy the final model using a Streamlit web application.

## Dataset

The project uses the publicly available Flight Price Prediction dataset from Kaggle, available [here](https://www.kaggle.com/datasets/shubhambathwal/flight-price-prediction?select=Clean_Dataset.csv)

### Features

| Feature          | Description                  |
| ---------------- | ---------------------------- |
| Airline          | Airline operating the flight |
| Source City      | Origin city                  |
| Destination City | Destination city             |
| Departure Time   | Time bucket of departure     |
| Arrival Time     | Time bucket of arrival       |
| Stops            | Number of intermediate stops |
| Duration         | Flight duration (hours)      |
| Class            | Economy or Business          |
| Days Left        | Days before departure        |
| Price            | Target variable              |

## Project Workflow

### Data Cleaning

The dataset contained an index column (Unnamed) which was removed as it contained no predictive information.

No missing values or duplicate records were found, so neither imputation nor duplicate removal was required.

### Exploratory Data Analysis


#### Target Variable

The target variable exhibited a right-skewed distribution, with a large concentration of low-priced flights and a smaller number of expensive tickets. Investigation showed that these higher prices corresponded primarily to Business Class fares rather than erroneous observations.

<img src="images/price_distribution.png" width="700">

#### Numerical Features

The dataset had two numerical features - duration and days_left.

* Several long-duration flights (~50 hours) were manually inspected. They primarily represented journeys with extended layovers rather than data-quality issues and were therefore retained.
* Days Left exhibited an approximately uniform distribution with no outliers or suspicious values. The minimum value of one day was consistent with the dataset and problem context. 

#### Categorical Features

The dataset had 8 categorical values - airline, flight, source_city, departure_time, stops, arrival_time, destination_city, class

* Business-class tickets are substantially more expensive than economy tickets, with a median fare approximately nine times higher.
* Delhi and Mumbai are the most represented source cities.
* Median ticket prices vary across source cities, with Kolkata and Chennai showing higher median fares than Delhi and Hyderabad.
* Differences are moderate rather than dramatic, suggesting source city may influence price but is unlikely to be the strongest predictor.
* Although business-class fares exhibit a higher absolute standard deviation, their variation relative to the mean is lower than economy fares, indicating that business-class pricing is comparatively more consistent.


### Feature Engineering

* The categorical features were encoded as follows:
 - airline, source_city, departure_time, arrival_time and destination_city were one hot encoded.
 - class and stops had a natural hierarchical order, hence they were ordinally encoded 
* Although departure time has a chronological order, ordinal encoding would incorrectly imply equal spacing and a monotonic relationship between categories. Time of day is also cyclical—late night is adjacent to early morning—so assigning integers would introduce artificial relationships. One-hot encoding was chosen to let the model learn the effect of each time bucket independently
* EDA showed that flight number contained pricing information. However, the feature had 1561 unique categories and a highly fragmented distribution. The top 100 flights represented less than half of the dataset, making frequency-based grouping ineffective. Since this was a portfolio project focused on building an interpretable baseline model, the feature was dropped rather than introduce high-dimensional encoding or target encoding complexity.

### Preprocesing Pipeline

To ensure consistent preprocessing during both training and inference, all feature transformations were encapsulated within a Scikit-learn Pipeline. This combines preprocessing and model training into a single object, preventing training-serving skew and simplifying serialization and deployment.

The pipeline consisted of the following:
* Column Transformer - Divides the columns correctly into ordinal, one hot and numeric
* OneHotEncoder - Transforms categorical columns into one hot encoding
* Ordinal Encoder - Transforms hierarchical categorical columns into ordinal encoding
* Pipeline - Combines preprocessing and model training into a single reusable object

The initial pipeline.fit() was only to verify that the preprocessing pipeline was functioning correctly and to inspect the learned coefficients for sanity. 

Scikit-learn follows a convention where all scoring metrics are maximized. Since RMSE is an error metric that should be minimized, sklearn returns its negative value (neg_root_mean_squared_error). We multiply by -1 to obtain the actual RMSE.

### Baseline Model

A Linear Regression model was used as the baseline. Using 5-fold cross-validation on the training data, the model achieved:

| Metric | Value |
|:------|------:|
| Mean RMSE | ₹6,809.76 ± 33.34 |
| Mean R² | 0.9100 ± 0.0008 |

These results indicate that the model explains approximately 91% of the variance in flight prices while maintaining highly consistent performance across all validation folds. The low standard deviation suggests that the model generalizes consistently across different subsets of the training data and provides a strong benchmark for evaluating more complex regression models.

### Model Selection

The actual model evaluation began with 5-fold cross-validation on the training data. Since cross-validation trains a fresh model for each fold, the earlier fit wasn't used for performance reporting.

During initial model comparison, 5-fold cross-validation was executed with n_jobs=-1 to parallelize independent validation folds. While linear models and a Decision Tree completed successfully, the default Random Forest configuration resulted in prohibitively long execution times.

The local development environment was limited to 8 GB RAM. Running multiple Random Forest folds concurrently created significant memory pressure, as each fold independently fitted a 100-tree ensemble on a large training subset. Increasing parallelism therefore did not improve runtime and likely introduced resource contention.

Cross-validation parallelism was reduced from n_jobs=-1 to n_jobs=2, and tree depth was constrained during candidate screening. 

| Model | Train RMSE | CV RMSE | CV RMSE Std | Train R² | CV R² | CV R² Std |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear Regression | 6808.791 | 6809.758 | 33.343 | 0.910 | 0.910 | 0.00083 |
| Ridge | 6808.847 | 6809.793 | 33.287 | 0.910 | 0.910 | 0.00082 |
| Lasso | 6808.886 | 6809.852 | 33.181 | 0.910 | 0.910 | 0.00082 |
| Decision Tree | 543.239 | 3521.123 | 63.610 | 0.999 | 0.976 | 0.00083 |
| Random Forest | **1126.448** | **2781.797** | **30.078** | **0.998** | **0.985** | **0.00030** |
| Gradient Boosting | 4947.200 | 4953.359 | 21.491 | 0.952 | 0.952 | 0.00040 |

Six regression models were evaluated using 5-fold cross-validation. Linear Regression, Ridge, and Lasso produced nearly identical performance (CV RMSE ≈ ₹6.81K, CV R² ≈ 0.91), indicating that linear relationships and coefficient regularization were insufficient to capture the underlying pricing patterns. The significantly lower errors achieved by tree-based models suggest that the dataset contains important nonlinear relationships and feature interactions. Decision Tree reduced the CV RMSE to ₹3.52K but exhibited substantial overfitting, evidenced by the large gap between training and validation metrics. Random Forest achieved the best overall predictive performance (CV RMSE ≈ ₹2.78K, CV R² ≈ 0.985), although a moderate train-validation gap indicated some remaining overfitting. Gradient Boosting produced lower predictive performance (CV RMSE ≈ ₹4.95K) but demonstrated excellent generalization with an almost negligible train-validation gap and significantly lower computational cost than Random Forest. Based on these observations, Linear Regression, Ridge, and Lasso were excluded from further consideration, while Decision Tree, Random Forest, and Gradient Boosting were shortlisted for hyperparameter tuning to determine the final production model.

#### Hyperparameter Tuning

Considering that Random Forest, and Gradient Boosting are heavy models and take time to run, a search using GridSearch CV was computationally expensive on local hardware, so a RandomizedSearchCV was used while exploring the most influential hyperparameters.

Three machine learning models were evaluated using 5-fold cross-validation: Decision Tree, Gradient Boosting, and Random Forest. Model selection was based primarily on the cross-validation RMSE, as it provides a better estimate of generalization performance than the training error alone.

| Model | Train RMSE | CV RMSE | CV RMSE Std | Best Parameters |
| :--- | ---: | ---: | ---: | :--- |
| Decision Tree | 2238.713 | 2999.056 | 36.434 | max_depth=40, min_samples_split=20 |
| Gradient Boosting | 4495.025 | 4515.188 | 22.895 | n_estimators=300, learning_rate=0.2, max_depth=3 |
| Random Forest | **1756.575** | **2788.223** | **10.724** | n_estimators=300, max_depth=40, min_samples_split=5, max_features="sqrt" |

Among the evaluated models, the Random Forest Regressor achieved the lowest training RMSE (1756.57), the lowest cross-validation RMSE (2788.22), and the smallest cross-validation standard deviation (10.72). This indicates that it not only achieved the best predictive performance but also exhibited the most consistent performance across different validation folds.

Although Gradient Boosting had improved performance via tuning, it remained substantially behind the Decision Tree and Random Forest models. Given the computational cost of further exhaustive tuning on local hardware and the remaining performance gap, additional optimization of Gradient Boosting was not pursued.

Although the Random Forest model shows some degree of overfitting, evidenced by the gap between the training and cross-validation RMSE, it still generalizes better than the Decision Tree and significantly outperforms the Gradient Boosting model. Therefore, the Random Forest Regressor was selected as the final model for evaluation on the unseen test dataset.

### Final Model Performance

The Random Forest model was trained on the entire training data using best parameters from Randomised CV

The tuned Random Forest model achieved strong performance on the unseen test set.

| Metric | Value |
| :--- | ---: |
| RMSE | **2771.64** |
| MAE | **1249.52** |
| R² | **0.9851** |

The test RMSE is very close to the cross-validation RMSE (2788.22), indicating that the model generalizes well and does not exhibit significant overfitting. Furthermore, an R² score of 0.9851 suggests that the model explains approximately 98.5% of the variance in flight prices.

### Feature Importance and Residual Plot

Cabin class is by far the most influential feature in predicting flight prices, contributing approximately 77% of the overall feature importance. This aligns with domain knowledge, as Business Class tickets are substantially more expensive than Economy class tickets. Flight duration, airline, days left before departure, and the number of stops also contribute to price prediction, but to a much lesser extent.

The feature importance analysis shows that cabin class is the dominant predictor of flight prices, followed by flight duration, airline, days left before departure, and number of stops. This aligns well with domain knowledge of airline pricing. 

<img src="images/feature_importance.png" width="700">

The residual plot indicates that prediction errors are generally centered around zero with no obvious systematic pattern, suggesting that the model has captured the underlying relationships effectively. The spread of residuals increases for higher-priced flights, indicating larger absolute prediction errors for expensive tickets, which is expected in real-world pricing data.

<img src="images/residual_plot.png" width="700">

## Future Improvements

Although the current model achieves strong predictive performance, several enhancements could further improve the project:

* Explore advanced gradient boosting frameworks such as XGBoost, LightGBM, and CatBoost for improved predictive performance.
* Investigate target encoding or learned embeddings for high-cardinality features such as flight number.
* Incorporate additional external features such as airline ratings, holiday calendars, seasonal demand, and weather conditions.
* Build an automated training pipeline with experiment tracking and model versioning using MLflow.
* Containerize the application with Docker and deploy it on a cloud platform for production use.