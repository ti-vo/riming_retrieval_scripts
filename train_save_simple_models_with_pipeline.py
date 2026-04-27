# based on tests in /home/tvogl/plotting_preprocessing_training_data_with_VISSS
# and preprocessing+simple_ANN_with_VISSS_playground (this one is the simpler not the two-stage approach)
# random forest seems to be best suited

import glob
import copy
import os
import joblib
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, KFold, TimeSeriesSplit
from sklearn.metrics import f1_score, mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, MinMaxScaler, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import PolynomialFeatures
from sklearn.utils import resample

# function definitions
def load_data(path_pattern):
    files = glob.glob(path_pattern)
    return xr.open_mfdataset(files)

def create_save_dir(base_dir, features, model_name):
    name = "_".join(sorted(features))
    path = os.path.join(base_dir, name, model_name)
    os.makedirs(path, exist_ok=True)
    print(f"created save directory {path}")
    return path

def evaluate_and_save(model, X_train, y_train, X_test, y_test, save_dir, model_name, features):
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    r2_train = r2_score(y_train, y_pred_train)
    r2_test = r2_score(y_test, y_pred_test)
    mse_train = mean_squared_error(y_train, y_pred_train)
    mse_test = mean_squared_error(y_test, y_pred_test)
    mae_train = mean_absolute_error(y_train, y_pred_train)
    mae_test = mean_absolute_error(y_test, y_pred_test)
    rmse_train = np.sqrt(mse_train)
    rmse_test = np.sqrt(mse_test)

    # Fit linear regression to test set
    linreg = LinearRegression()
    linreg.fit(y_test.reshape(-1, 1), y_pred_test)
    slope = linreg.coef_[0]
    intercept = linreg.intercept_
    line_x = np.linspace(0, 1, 100)
    line_y = linreg.predict(line_x.reshape(-1, 1))

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_test, y_pred_test, alpha=0.6, color='crimson', s=100, label=f'R2={r2_test:.3f}\nMSE={mse_test:.3f}')
    ax.plot([0, 1], [0, 1], color='black', label='y=x')
    ax.plot(line_x, line_y, color='blue', linestyle='--', label=f'Fit: y={slope:.2f}x + {intercept:.2f}')
    ax.set_xlim(0, 0.9)
    ax.set_ylim(0, 0.9)
    ax.set_xlabel("FR$_{VISSS}$")
    ax.set_ylabel("Predicted FR")
    ax.set_title(f"{model_name} using {features}")
    ax.legend()
    fig.savefig(os.path.join(save_dir, "test_set_scatter.png"))
    plt.close(fig)

    # Alternative: density plot using 2D histogram
    fig, ax = plt.subplots(figsize=(5, 5))
    hb = ax.hexbin(y_test, y_pred_test, gridsize=50, cmap='Reds', bins='log')
    ax.plot([0, 1], [0, 1], color='black', label='y=x')
    ax.plot(line_x, line_y, color='blue', linestyle='--', label=f'Fit: y={slope:.2f}x + {intercept:.2f}')
    ax.set_xlim(0, 0.9)
    ax.set_ylim(0, 0.9)
    ax.set_xlabel("FR$_{VISSS}$")
    ax.set_ylabel("Predicted FR")
    ax.set_title(f"{model_name} using {features}")
    cb = fig.colorbar(hb, ax=ax, label='log10(N)')
    ax.legend()
    fig.savefig(os.path.join(save_dir, "test_set_density_plot.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_train, y_pred_train, alpha=0.6, color='crimson', s=100, label=f'R2={r2_train:.3f}\nMSE={mse_train:.3f}')
    ax.plot([0, 1], [0, 1], color='green')
    ax.set_xlim(0, 0.9)
    ax.set_ylim(0, 0.9)
    ax.set_xlabel("FR$_{VISSS}$")
    ax.set_ylabel("Predicted FR")
    ax.set_title(f"{model_name} using {features}")
    ax.legend()
    fig.savefig(os.path.join(save_dir, "train_set_scatter.png"))
    plt.close(fig)

    joblib.dump(model, os.path.join(save_dir, "model.joblib"))

    with open(os.path.join(save_dir, "metrics.txt"), "w") as f:
        f.write(f"R2 test: {r2_test}\nMSE test: {mse_test}\nRMSE test: {rmse_test}\nMAE test: {mae_test}\n")
        f.write(f"R2 train: {r2_train}\nMSE train: {mse_train}\nRMSE train: {rmse_train}\nMAE train: {mae_train}\n")
        f.write(f"Linear Fit (test set): slope = {slope}, intercept = {intercept}\n")
        if hasattr(model, 'get_params'):
            f.write(f"Best Params: {model.get_params()}\n")

# load the data set
training_data = load_data('/path/to/*peaktree_500m_modified.nc')
results_dir = "results_pipeline/"

# define different feature combinations
feature_combinations = [

    ["rimed_peak_v", "rimed_peak_Z", "Ze", "SEW", "skewness", "sw"],
    ["rimed_peak_v", "rimed_peak_Z", "Ze", "SEW"],
    ["rimed_peak_v", "rimed_peak_Z", "Ze", "SEW", "skewness", "kurtosis"],
    ["rimed_peak_v", "rimed_peak_Z", "Ze", "SEW", "skewness"],
    ["rimed_peak_v", "rimed_peak_Z"],
    ["MDV", "Ze", "skewness", "kurtosis", "sw", "SEW"],
    ["MDV", "sw", "Ze"],
    ["MDV", "Ze", "sw", "SEW"],
    ["MDV", "Ze", "skewness", "SEW"],
    ["Ze", "skewness", "kurtosis", "SEW", "sw"],
    ["Ze", "skewness", "SEW"],


    # Add more combinations as needed
]

regression_models = ["PolynomialFit", "MLP", "RandomForest", "linear_model", "GradientBoostingRegressor"]
regression_models = ["Ridge", "RandomForest", "GradientBoosting", "MLP"]

pipelines = {
    "RandomForest": {
        "pipeline": Pipeline([
            ('scaler', RobustScaler()),
            ('regressor', RandomForestRegressor(random_state=42, n_jobs=-1))
        ]),
        "param_grid": {
            'regressor__n_estimators': [7, 17, 25, 50],
            'regressor__max_depth': [None, 5, 10]
        }
    },
    "MLP": {
        "pipeline": Pipeline([
            ('scaler', RobustScaler()),
            ('regressor', MLPRegressor(random_state=42, max_iter=400, early_stopping=True))
        ]),
        "param_grid": {
            'regressor__hidden_layer_sizes': [(2,), (3,), (8,), (10,), (20,), (11, 11)],
            'regressor__alpha': [0.0001, 0.001]
        }
    },
    "Ridge": {
        "pipeline": Pipeline([
            ('scaler', RobustScaler()),
            ('regressor', Ridge())
        ]),
        "param_grid": {
            'regressor__alpha': [0.1, 1.0, 10.0]
        }
    },
    "GradientBoosting": {
        "pipeline": Pipeline([
            ('scaler', RobustScaler()),
            ('regressor', GradientBoostingRegressor(random_state=42))
        ]),
        "param_grid": {
            'regressor__n_estimators': [7, 10, 50, 100, 200],
            'regressor__learning_rate': [0.1, 0.08],
            'regressor__max_depth': [2, 3]
        }
    },
    "PolynomialFit": {
        "pipeline": Pipeline([
            ('scaler', RobustScaler()),
            ('poly', PolynomialFeatures(degree=4)),
            ('regressor', LinearRegression())
        ]),
        "param_grid": {}  # No hyperparameters to tune for PolynomialFeatures + LinearRegression
    }
}


# remove unphysically high values and apply a strong turbulence filter
subset = training_data
#subset = subset.where((training_data.SEW < 4) & (np.log10(training_data.EDR) < -5) & (training_data.Ze > -20))
subset = subset.where(abs(subset["kurtosis"])<10)
#subset = subset.where(subset["SEW"]>0)
subset = subset.where((np.log10(subset.EDR) < -4) & (subset.Ze > -5))
subset = subset.where(subset["SEW"] < 10)

# remove data points where the standard deviation of either FR or Ze / SEW is too large
#std_SEW = subset.SEW.groupby(subset["matching VISSS time"]).std()
#std_Ze = subset.Ze.groupby(subset["matching VISSS time"]).std()
#valid_std_SEW = std_SEW.where((std_SEW <= 0.5) & (std_Ze < 1)).dropna("matching VISSS time")
#subset = subset.where(subset["matching VISSS time"].isin(valid_std_SEW["matching VISSS time"].values))
subset = subset.where(subset.std_FR_3min < 0.2)

create_save_dir(results_dir, feature_combinations[0], regression_models[0])

fig = plt.figure()
ax = fig.add_subplot(projection='3d')
s = ax.scatter(xs=subset.MDV, ys=subset.Ze, zs=subset.SEW, c=subset["matching FR"])
ax.set_ylabel('Ze [dBZ]')
ax.set_zlabel('SEW [m s$^{-1}$]')
ax.set_xlabel('MDV')
fig.colorbar(s, pad=0.1)
fig.tight_layout()
fig.savefig(results_dir + '3D_plot_Ze_SEW_MDV.png')


for features in feature_combinations:
    features.sort()
    print(features)
    # exclude nan time steps (filter out any time steps where any variable has NaN values)
    if "rimed_peak_Z" in features:
        subset_2 = subset.where(subset["rimed_peak_Z"]>-15)
    else:
        subset_2 = copy.deepcopy(subset)
    data_set = subset_2[features + ["matching FR"]].to_array()

    save_dir_combination = create_save_dir(results_dir, features, regression_models[0])

    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    s = ax.scatter(xs=data_set[0, :].values, ys=data_set[1, :].values, zs=data_set[2, :].values,
                   c=data_set[-1, :].values)
    ax.set_ylabel(data_set['variable'].values[1])
    ax.set_zlabel(data_set['variable'].values[2])
    ax.set_xlabel(data_set['variable'].values[0])
    fig.colorbar(s, pad=0.1)
    fig.tight_layout()
    fig.savefig(
        f"{save_dir_combination}/3D_plot_{data_set['variable'].values[1]}{data_set['variable'].values[0]}{data_set['variable'].values[2]}.png")

    mask = np.any(np.isnan(data_set), axis=0)
    cleaned_ds = subset_2.sel(time=~mask)

    X = cleaned_ds[features]
    Y = cleaned_ds['matching FR']

    # splitting (needs to be done before all other steps): to maintain test set integrity

    # Convert X and y to numpy for use with sklearn
    X_np = X.to_array().values.transpose((1, 0))  # Transpose to align dimensions correctly
    y_np = Y.values
    X_train, X_test, y_train, y_test = train_test_split(X_np, y_np, test_size=0.25,
                                                        shuffle=True,
                                                        # shuffle should be set to False for time series data:
                                                        # shuffling may lead to data leakage (model sees test set features during training)
                                                        random_state=42)

    # !! First resample, then scale
    threshold = 0.5
    mask = y_train > threshold

    # Resampling
    n = 5 #if "rimed peak Z" in features else 5
    X_strong_riming = X_train[mask, :]
    y_strong_riming = y_train[mask]

    # Up-sample the strong riming events
    X_strong_riming_resampled, y_strong_riming_resampled = resample(
        X_strong_riming, y_strong_riming,
        replace=True,  # Allow replacement to create new synthetic samples
        n_samples=round(len(y_train[~mask]) / n)  # Match the number of low riming events
        # and divide by n so that not such a large number of synthetic data points are created
    )

    # optional: Downsample very small values to a specific count
    if "rimed_peak_Z" not in features:
        very_small_mask = y_train < 0.1
        desired_count = np.min([np.sum(very_small_mask), 14000]) # 14000
        X_very_small = X_train[very_small_mask, :]
        y_very_small = y_train[very_small_mask]

        X_very_small_resampled, y_very_small_resampled = resample(X_very_small, y_very_small,
                                                              replace=False,
                                                              n_samples=desired_count)  # desired_count is how many you want to keep

        X_combined = np.vstack([X_train[~mask & ~very_small_mask, :], X_strong_riming_resampled, X_very_small_resampled])
        y_combined = np.concatenate([y_train[~mask & ~very_small_mask], y_strong_riming_resampled, y_very_small_resampled])
    else:
        X_combined = np.vstack([X_train[~mask, :], X_strong_riming_resampled])
        y_combined = np.concatenate([y_train[~mask], y_strong_riming_resampled])  

    ##comment this out if you don't want to resample
    X_train = X_combined
    y_train = y_combined




    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    # Histogram before resampling
    axes[0].hist(y_train, bins=50, color='skyblue', edgecolor='black')
    axes[0].set_title("Original Distribution (y_train)")
    axes[0].set_xlabel("Rime Fraction")
    axes[0].set_ylabel("Count")
    
    # Histogram after resampling
    axes[1].hist(y_combined, bins=50, color='salmon', edgecolor='black')
    axes[1].set_title("Distribution After Resampling")
    axes[1].set_xlabel("Rime Fraction")
    fig.savefig(
        f"{save_dir_combination}/resampled_data.png")
    

 

    for model_name, config in pipelines.items():

        print(f"training {model_name} with features: {features}")
        grid = GridSearchCV(
            config["pipeline"],
            config["param_grid"],
            scoring = 'r2',
            cv = KFold(n_splits=3, shuffle=True, random_state=42),
            #cv = TimeSeriesSplit(n_splits=3),
            n_jobs=-1,
            verbose=1
        )
        grid.fit(X_train, y_train)
        save_dir = create_save_dir(results_dir, features, model_name)
        evaluate_and_save(grid.best_estimator_, X_train, y_train, X_test, y_test, save_dir, model_name, features)