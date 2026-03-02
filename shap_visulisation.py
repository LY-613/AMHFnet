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
import shap
import matplotlib.pyplot as plt
import joblib

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

file_path = './Data/data.xlsx'
data = pd.read_excel(file_path)

element_columns = ['C', 'Mn', 'Si', 'Cr', 'Cu', 'Mo', 'Ni', 'Nb', 'Ti', 'V', 'Al', 'P', 'S', 'N']
physical_columns = ['Temp', 'Strain rate', 'True Strain']

unique_compositions = data[element_columns].drop_duplicates()
kf = KFold(n_splits=10)


# 初始化结果存储
all_stats = []
r2 = []
rmse = []
mae = []
r2_best = []
rmse_best = []
mae_best = []

def plot_all_stress_strain_curves(data, predictions):
    plt.rcParams.update({'font.size': 20})
    unique_conditions = data.drop_duplicates(subset=['Temp'] + element_columns)
    for _, condition in unique_conditions.iterrows():
        temp = condition['Temp']
        composition = condition[element_columns].to_dict()

        mask = (data['Temp'] == temp) & (data[element_columns] == pd.Series(composition)).all(axis=1)
        filtered_data = data[mask]
        filtered_preds = predictions[mask] 

        if len(filtered_preds) == 0 or len(filtered_data) == 0:
            continue  
        strain_rates = filtered_data['Strain rate'].unique()

        plt.figure(figsize=(10, 8))

        color_cycle = iter(plt.rcParams['axes.prop_cycle'].by_key()['color'])

        for rate in strain_rates:
            true_curve = filtered_data[filtered_data['Strain rate'] == rate]
            pred_curve = filtered_preds[filtered_data['Strain rate'] == rate].squeeze()

            color = next(color_cycle)  # Fetch color from the cycle
            plt.plot(
                true_curve['True Strain'], 
                true_curve['True Stress'], 
                label=f'True, Strain Rate={rate}', 
                color=color
            )
            plt.plot(
                true_curve['True Strain'], 
                pred_curve, '--', 
                label=f'Pred, Strain Rate={rate}', 
                color=color
            )
            y_max = true_curve['True Stress'].max()

        plt.ylim(0, y_max * 1.15)
        plt.xlabel('True Strain', fontsize=20) 
        plt.ylabel('True Stress (MPa)', fontsize=20) 
        plt.title(f"Temp={temp}K, Composition={composition}", fontsize=12)  
        plt.legend(loc='lower right', fontsize=16, framealpha=0.4) 
        plt.grid(True)

        composition_str = "_".join([f"{k}={v}" for k, v in composition.items()])
        file_name = f"Temp={temp}K_{composition_str}.png".replace("/", "-") 
        output_dir = './Images'
        file_path = os.path.join(output_dir, file_name)

        plt.savefig(file_path, bbox_inches='tight')
        plt.close()


for fold, (train_idx, test_idx) in enumerate(kf.split(unique_compositions)):
    if fold >= 0:
        train_compositions = unique_compositions.iloc[train_idx]
        test_compositions = unique_compositions.iloc[test_idx]
        
        train_data = data.merge(train_compositions, on=element_columns)
        test_data = data.merge(test_compositions, on=element_columns)
        
        # training set
        X_train_compositions = train_data[element_columns].values
        X_train_features = train_data[physical_columns].values
        y_train = train_data['True Stress'].values
        
        # test set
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
        
        X_train = torch.cat((torch.from_numpy(X_train_features_scaled), torch.from_numpy(X_train_compositions_pca)), dim=1)
        X_test = torch.cat((torch.from_numpy(X_test_features_scaled), torch.from_numpy(X_test_compositions_pca)), dim=1)
        
        model = TabNetRegressor(
        )
        model.load_model(f"./weights/models_{fold+1}.zip")
        predictions = model.predict(X_test.cpu().detach().numpy())

        # SHAP
        X_test_compositions_original = pca.inverse_transform(X_test_compositions_pca)
        X_test_full_original = np.concatenate([X_test_features_scaled, X_test_compositions_original], axis=1)

        explainer = shap.Explainer(model.predict, X_test.cpu().detach().numpy())
        shap_values_pca = explainer.shap_values(X_test.cpu().detach().numpy())

        shap_values_original = np.dot(shap_values_pca[:, len(physical_columns):], pca.components_)

        full_shap_values = np.hstack([shap_values_pca[:, :len(physical_columns)], shap_values_original])


        feature_names = physical_columns + element_columns
        key_features = ["C", "Cr", "Strain rate", "Temp"]

        np.save(f"./shap/shap_values_fold{fold+1}.npy", full_shap_values)
        np.save(f"./shap/X_test_full_original_fold{fold+1}.npy", X_test_full_original)
        joblib.dump(feature_names, f"./shap/feature_names_fold{fold+1}.pkl")

        for feat in key_features:
            plt.figure(figsize=(6, 5))
            shap.dependence_plot(
                ind=feat,
                shap_values=full_shap_values,
                features=X_test_full_original,
                feature_names=feature_names,
                interaction_index=None,
                show=False
            )
            plt.title(f"SHAP Dependence Plot: {feat}", fontsize=12)
            plt.xlabel(f"{feat} value", fontsize=10)
            plt.ylabel("SHAP value (impact on output)", fontsize=10)
            plt.tight_layout()
            plt.savefig(f"./shap/SHAP_{fold+1}_dependence_{feat}.png", dpi=300)
            plt.close()