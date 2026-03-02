import torch
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np
from networks.model import TabNetRegressor
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

all_stats = []
r2 = []
rmse = []
mae = []
r2_best = []
rmse_best = []
mae_best = []


# dataset  
file_path = './Data/data.xlsx'
data = pd.read_excel(file_path)

# define features
element_columns = ['C', 'Mn', 'Si', 'Cr', 'Cu', 'Mo', 'Ni', 'Nb', 'Ti', 'V', 'Al', 'P', 'S', 'N']
physical_columns = ['Temp', 'Strain rate', 'True Strain']

# data splitting for 10-fold validation
unique_compositions = data[element_columns].drop_duplicates()
kf = KFold(n_splits=10)

for fold, (train_idx, test_idx) in enumerate(kf.split(unique_compositions)):
    if fold >= 0:
        train_compositions = unique_compositions.iloc[train_idx]
        test_compositions = unique_compositions.iloc[test_idx]
        
        train_data = data.merge(train_compositions, on=element_columns)
        test_data = data.merge(test_compositions, on=element_columns)

        X_train_compositions = train_data[element_columns].values
        X_train_features = train_data[physical_columns].values
        y_train = train_data['True Stress'].values
        
        X_test_compositions = test_data[element_columns].values
        X_test_features = test_data[physical_columns].values
        y_test = test_data['True Stress'].values
        
        scaler = StandardScaler()
        X_train_features_scaled = scaler.fit_transform(X_train_features)
        X_test_features_scaled = scaler.transform(X_test_features)
        
        # PCA
        n_components = 8
        pca = PCA(n_components=n_components)
        X_train_compositions_pca = pca.fit_transform(X_train_compositions)
        X_test_compositions_pca = pca.transform(X_test_compositions)

        X_test = torch.cat((torch.from_numpy(X_test_features_scaled), torch.from_numpy(X_test_compositions_pca)), dim=1)
        
        # load model
        model = TabNetRegressor()
        model.load_model(f"./weights/models_{fold+1}.zip")

        # prediction with test dataset
        predictions = model.predict(X_test.cpu().detach().numpy())

        test_data_with_pred = test_data.copy()
        test_data_with_pred['prediction'] = predictions

        r2.append(r2_score(y_test, predictions))
        mae.append(mean_absolute_error(y_test, predictions))
        rmse.append(np.sqrt(mean_squared_error(y_test, predictions)))
        test_df_predictions = pd.DataFrame(predictions)
        test_df_predictions.to_csv(f'./prediction_output/results_fold{fold+1}.csv', index=False)

print(f"Average R²: ", r2)
print(f"Average MAE: ", mae)
print(f"Average RMSE: ",rmse)




