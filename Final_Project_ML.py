# ======================== Car Price Prediction App 🚗 =======================
# Import Libraries
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder , StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
import pickle
from sklearn.model_selection import GridSearchCV


# Home function to display title and an image
def Home():
    st.title("Car Price Prediction 🚗")  # Set the title for the page
    # Display an image
    st.image(r"C:\Users\USER\Desktop\Leonardo_Phoenix_10_A_futuristic_hightech_illustration_of_a_co_3.jpg")

# Load the dataset
data = pd.read_csv(r"C:\Users\USER\Desktop\cardekho.csv")
del data["max_power"]  # Remove the "max_power" column
del data["name"]  # Remove the "name" column

# Function to explore the data and show summary statistics
def read_explor():
    st.title("Predict car prices")  # Set the title for the page
    st.write("========================================================================")
    st.table(data.sample(10))  # Show a sample of 10 rows of the dataset
    st.write("========================================================================")
    st.write("shape of data")  # Display the shape (rows, columns) of the dataset
    a,b = data.shape
    st.write(f"(Rows = {a} , Columns = {b})")
    st.write("========================================================================")
    st.write("Type of each column")  # Display the data type of each column
    st.write(data.dtypes)
    st.write("========================================================================")
    st.write("Numerical data")  # Display numerical columns
    st.table(data.select_dtypes(exclude="object").sample(10))
    st.write("Description of it")  # Show the description of numerical data
    st.table(data.describe(exclude="object"))
    st.write("========================================================================")
    st.write("Categorical data")  # Display categorical columns
    st.table(data.select_dtypes(include="object").sample(10))
    st.write("Description of it")  # Show the description of categorical data
    st.table(data.describe(include="object"))
    st.write("========================================================================")

# Function to handle missing data by filling in with mean or median
def Missing_Data():
    data = pd.read_csv(r"C:\Users\USER\Desktop\cardekho.csv")
    del data["max_power"]  # Remove the "max_power" column
    del data["name"]  # Remove the "name" column
    st.title("Missing Data")  # Title of the section
    st.write("See and count columns that contain missing data")
    st.write("========================================================================")
    st.write("Before dealing with missing data")  # Display missing data count before cleaning
    st.write(data.isna().sum())
    st.write("""We see that there are 3 columns with missing data\n 
    1- mileage(km/ltr/kg)\n 
    2- engine\n
    3- seats\n
    """)
    st.write("========================================================================")
    
    st.write("Description mileage(km/ltr/kg) column")  # Show the description of the "mileage" column
    st.write(data["mileage(km/ltr/kg)"].describe())
    data['mileage(km/ltr/kg)'].fillna(data['mileage(km/ltr/kg)'].mean(), inplace=True)  # Fill missing data with the mean
    st.write("========================================================================")
    
    st.write("Description engine column")  # Show the description of the "engine" column
    st.write(data["engine"].describe())
    data["engine"].fillna(data["engine"].median(),inplace=True)  # Fill missing data with the median
    st.write("========================================================================")
  
    st.write("Description seats column")  # Show the description of the "seats" column
    st.write(data["seats"].describe())
    data["seats"].fillna(data["seats"].median(), inplace=True)  # Fill missing data with the median
    st.write("========================================================================")
    st.write("After dealing with missing data")  # Display missing data count after cleaning
    st.write(data.isna().sum())
    st.write("We see that there are no columns with missing data")
    
# Creating a copy of the dataset for encoding categorical features
data['mileage(km/ltr/kg)'].fillna(data['mileage(km/ltr/kg)'].mean(), inplace=True)  # Fill missing data with the mean
data["engine"].fillna(data["engine"].median(),inplace=True)  # Fill missing data with the median
data["seats"].fillna(data["seats"].median(), inplace=True)  # Fill missing data with the median

data_num = data.copy()
label_Encoder = LabelEncoder()  # Initialize LabelEncoder to encode categorical variables

# Encoding categorical variables
data_num['fuel'] = label_Encoder.fit_transform(data['fuel'])  # Encode fuel column
data_num['seller_type'] = label_Encoder.fit_transform(data['seller_type'])  # Encode seller_type column
data_num['transmission'] = label_Encoder.fit_transform(data['transmission'])  # Encode transmission column
data_num['owner'] = label_Encoder.fit_transform(data['owner'])  # Encode owner column

# Function to display the encoding process
def Encoding():
    st.title("Encoding")  # Set the title for the encoding section
    st.write("Before Encoding")  # Show the dataset before encoding
    st.write("We see that there are 4 columns containing Categorical data [fuel, seller_type, transmission, owner]")
    st.table(data.sample(10))
    a,b = data.shape
    st.write(f"(Rows = {a} , Columns = {b})")
    st.write("Let's see how the data became after the encoding process")
    st.write("========================================================================")
    st.write("After Encoding")  # Show the dataset after encoding
    st.write("We see that there are no columns containing Categorical data")
    st.table(data_num.sample(10))  # Display the first 10 rows after encoding
    a,b = data_num.shape
    st.write(f"(Rows = {a} , Columns = {b})")

# Function to detect and handle outliers
def outlier(data_num):
    fig = plt.figure(figsize=(20,15))  # Create a figure for the plot
    sns.set_context("notebook", font_scale=3)  # Set plot style
    sns.boxplot(data=data_num, width=0.8, fliersize=10)  # Create a box plot to visualize outliers
    plt.xticks(rotation=45, ha="right", fontsize=20)  # Customize x-axis labels
    plt.yticks(fontsize=20)  # Customize y-axis labels
    st.pyplot(fig)  # Display the plot
    
    # Handle outliers using IQR (Interquartile Range)
    for col in data_num:
        Q1 = data_num[col].quantile(0.25)  # First quartile
        Q3 = data_num[col].quantile(0.75)  # Third quartile
        IQR = Q3 - Q1  # Interquartile range
        lower_bound = Q1 - 1.5 * IQR  # Lower bound for outliers
        upper_bound = Q3 + 1.5 * IQR  # Upper bound for outliers
        data_num[col] = np.where(data_num[col] < lower_bound, lower_bound, np.where(data_num[col] > upper_bound, upper_bound, data_num[col]))  # Replace outliers with the bounds
    
    # Plot after handling outliers
    fig = plt.figure(figsize=(20,15))
    sns.set_context("notebook", font_scale=3)
    sns.boxplot(data=data_num, width=0.8, fliersize=10)
    plt.xticks(rotation=45, ha="right", fontsize=20)
    plt.yticks(fontsize=20)
    st.pyplot(fig)  # Display the plot after handling outliers

 
    
 
def model():
    # Load dataset
    data = pd.read_csv(r"C:\Users\USER\Desktop\cardekho.csv")
    
    # Drop unnecessary columns
    data.drop(['name', 'max_power'], axis=1, inplace=True)
    
    # Fill missing values with median/mode
    data['mileage(km/ltr/kg)'].fillna(data['mileage(km/ltr/kg)'].median(), inplace=True)
    data['engine'].fillna(data['engine'].median(), inplace=True)
    data['seats'].fillna(data['seats'].mode()[0], inplace=True)
    
    # Label encoding for categorical features
    le = LabelEncoder()
    data['fuel'] = le.fit_transform(data['fuel'])
    data['seller_type'] = le.fit_transform(data['seller_type'])
    data['transmission'] = le.fit_transform(data['transmission'])
    data['owner'] = le.fit_transform(data['owner'])
    
    # Standardization
    scaler = StandardScaler()
    numeric_features = ['year', 'km_driven', 'mileage(km/ltr/kg)', 'engine', 'seats']
    data[numeric_features] = scaler.fit_transform(data[numeric_features])
    
    # Handling outliers using IQR
    for col in data.select_dtypes(include=[np.number]).columns:
        Q1 = data[col].quantile(0.25)
        Q3 = data[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        data[col] = np.where(data[col] < lower_bound, lower_bound, np.where(data[col] > upper_bound, upper_bound, data[col]))
    
    # Separating target variable (Selling Price)
    X = data.drop('selling_price', axis=1)
    y = data['selling_price']
    
    # Splitting the dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    lr_mae = mean_absolute_error(y_test, lr_pred)
    lr_mse = mean_squared_error(y_test, lr_pred)
    lr_r2 = r2_score(y_test, lr_pred)
    
    # Decision Tree
    dt = DecisionTreeRegressor(max_depth=5)
    dt.fit(X_train, y_train)
    dt_pred = dt.predict(X_test)
    dt_mae = mean_absolute_error(y_test, dt_pred)
    dt_mse = mean_squared_error(y_test, dt_pred)
    dt_r2 = r2_score(y_test, dt_pred)
    
    # Random Forest
    rf = RandomForestRegressor(n_estimators=100)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_mae = mean_absolute_error(y_test, rf_pred)
    rf_mse = mean_squared_error(y_test, rf_pred)
    rf_r2 = r2_score(y_test, rf_pred)
    
    # Gradient Boosting
    gb = GradientBoostingRegressor()
    gb.fit(X_train, y_train)
    gb_pred = gb.predict(X_test)
    gb_mae = mean_absolute_error(y_test, gb_pred)
    gb_mse = mean_squared_error(y_test, gb_pred)
    gb_r2 = r2_score(y_test, gb_pred)
    
    # KNN Regressor
    knn = KNeighborsRegressor(n_neighbors=5)
    knn.fit(X_train, y_train)
    knn_pred = knn.predict(X_test)
    knn_mae = mean_absolute_error(y_test, knn_pred)
    knn_mse = mean_squared_error(y_test, knn_pred)
    knn_r2 = r2_score(y_test, knn_pred)
    
    # Results DataFrame
    results_df = pd.DataFrame({
        "Model": ["Linear Regression", "Decision Tree", "Random Forest", "Gradient Boosting", "KNN Regressor"],
        "MAE": [lr_mae, dt_mae, rf_mae, gb_mae, knn_mae],
        "MSE": [lr_mse, dt_mse, rf_mse, gb_mse, knn_mse],
        "R²": [lr_r2, dt_r2, rf_r2, gb_r2, knn_r2]
    })
    
    # Streamlit Display
    st.title("Model Results")
    st.write("### Results of Trained Models")
    st.dataframe(results_df.style.format({'MAE': '{:.2f}', 'MSE': '{:.2f}', 'R²': '{:.2f}'}), width=800)
    
    # Plot R² comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    results_df.set_index("Model")["R²"].plot(kind='bar', ax=ax, color='red')
    ax.set_title('Comparison of R² Between Models', fontsize=16)
    ax.set_xlabel('Model', fontsize=14)
    ax.set_ylabel('R²', fontsize=14)
    ax.set_xticklabels(results_df["Model"], rotation=45, ha='right', fontsize=12)
    st.pyplot(fig)
    

    # Hyperparameter tuning and model training
    
    # param_grid_rf = {'n_estimators': [100, 200], 'max_depth': [5, 10, 20]}
    # rf = GridSearchCV(RandomForestRegressor(), param_grid_rf, cv=5)
    # rf.fit(X_train, y_train)
    # rf_pred = rf.predict(X_test)
    # rf_mae = mean_absolute_error(y_test, rf_pred)
    # rf_mse = mean_squared_error(y_test, rf_pred)
    # rf_r2 = r2_score(y_test, rf_pred)
    
    # param_grid_gb = {'n_estimators': [100, 200], 'learning_rate': [0.01, 0.1]}
    # gb = GridSearchCV(GradientBoostingRegressor(), param_grid_gb, cv=5)
    # gb.fit(X_train, y_train)
    # gb_pred = gb.predict(X_test)
    # gb_mae = mean_absolute_error(y_test, gb_pred)
    # gb_mse = mean_squared_error(y_test, gb_pred)
    # gb_r2 = r2_score(y_test, gb_pred)
    
    # knn = KNeighborsRegressor(n_neighbors=5)
    # knn.fit(X_train, y_train)
    # knn_pred = knn.predict(X_test)
    # knn_mae = mean_absolute_error(y_test, knn_pred)
    # knn_mse = mean_squared_error(y_test, knn_pred)
    # knn_r2 = r2_score(y_test, knn_pred)
    
    # results_df = pd.DataFrame({
    #     "Model": ["Random Forest", "Gradient Boosting", "KNN Regressor"],
    #     "MAE": [rf_mae, gb_mae, knn_mae],
    #     "MSE": [rf_mse, gb_mse, knn_mse],
    #     "R²": [rf_r2, gb_r2, knn_r2]
    # })
    
    # Streamlit Display
    # st.title("Optimized Model Results")
    # st.write("### Results of Optimized Models")
    # st.dataframe(results_df.style.format({'MAE': '{:.2f}', 'MSE': '{:.2f}', 'R²': '{:.2f}'}), width=800)
    
    # # Plot R² comparison
    # fig, ax = plt.subplots(figsize=(10, 6))
    # results_df.set_index("Model")["R²"].plot(kind='bar', ax=ax, color='blue')
    # ax.set_title('Comparison of R² Between Optimized Models', fontsize=16)
    # ax.set_xlabel('Model', fontsize=14)
    # ax.set_ylabel('R²', fontsize=14)
    # ax.set_xticklabels(results_df["Model"], rotation=45, ha='right', fontsize=12)
    # st.pyplot(fig)
    
    rf = RandomForestRegressor(n_estimators=100)
    rf.fit(X_train, y_train)
    with open('random_forest_model.pkl', 'wb') as file:
        pickle.dump(rf, file)


def deployment():
    # Load the trained model
    with open('random_forest_model.pkl', 'rb') as file:
        model = pickle.load(file)
    
    # Set up the front-end interface
    st.title("Car Price Prediction App 🚗")
    st.write("Enter the car details to get an estimated price.")
    
    # Create input fields
    age = st.number_input("Car Age (in years):", min_value=0, max_value=50, value=5)
    km_driven = st.number_input("Kilometers Driven:", min_value=0, value=50000)
    fuel = st.selectbox("Fuel Type:", ["Petrol", "Diesel", "CNG"])
    seller_type = st.selectbox("Seller Type:", ["Dealer", "Individual"])
    transmission = st.selectbox("Transmission Type:", ["Manual", "Automatic"])
    owner = st.selectbox("Number of Previous Owners:", [0, 1, 2, 3])
    mileage = st.number_input("Mileage (km/ltr):", min_value=0.0, value=20.0)
    engine = st.number_input("Engine Capacity (CC):", min_value=500, max_value=5000, value=1500)
    seats = st.number_input("Number of Seats:", min_value=2, max_value=10, value=5)
    
    # Data preprocessing for input
    fuel_mapping = {"Petrol": 0, "Diesel": 1, "CNG": 2}
    seller_mapping = {"Dealer": 0, "Individual": 1}
    transmission_mapping = {"Manual": 0, "Automatic": 1}
    
    data = pd.DataFrame({
        'year': [age],
        'km_driven': [km_driven],
        'fuel': [fuel_mapping[fuel]],
        'seller_type': [seller_mapping[seller_type]],
        'transmission': [transmission_mapping[transmission]],
        'owner': [owner],
        'mileage(km/ltr/kg)': [mileage],
        'engine': [engine],
        'seats': [seats]
    })
    
    # Exchange rate from INR to USD
    exchange_rate = 0.012  # 1 INR = 0.012 USD (update with actual exchange rate)

    # Prediction button
    if st.button("Predict Price"):
        # Make the prediction
        prediction_inr = model.predict(data)[0]
        
        # Convert prediction to USD
        prediction_usd = prediction_inr * exchange_rate
        
        st.success(f"Estimated car price: ₹ {round(prediction_inr, 2)}")
        st.success(f"Estimated car price in USD: $ {round(prediction_usd, 2)}")
   
def main():
    st.title("Machine Learning")
    page = st.sidebar.radio("Choose a page",["Home","Read & Exploration Data","Missing Data","Encoding","Outlier","Models","Deployment"])
    if page == "Home":
        Home()
    elif page == "Read & Exploration Data":
        read_explor()
    elif page == "Missing Data":
        Missing_Data()
    elif page == "Encoding":
        Encoding()
    elif page == "Outlier":
        outlier(data_num) 
    elif page == "Models":
        model()
    elif page == "Deployment":
        deployment()
main()








