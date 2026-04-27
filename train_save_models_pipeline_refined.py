import copy
import datetime as dt
import joblib
import glob
import sys
import xarray as xr
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.utils import resample
import math
from sklearn.metrics import f1_score, mean_squared_error, mean_absolute_error, r2_score

# --- 1. Define candidate models and feature combinations ---
# function definitions
def load_data(path_pattern):
    files = glob.glob(path_pattern)
    return xr.open_mfdataset(files)

candidate_models = {
    "RandomForest_SEW_Ze_rimedZ_rimedV": {
        "features": ["SEW", "Ze", "rimed_peak_Z", "rimed_peak_v"],
        "pipeline": Pipeline([
            ('scaler', RobustScaler()),
            ('regressor', RandomForestRegressor(random_state=42, n_jobs=-1))
        ]),
        "param_grid": {
            'regressor__n_estimators': [7, 17, 24, 25, 26, 28, 30, 35, 50, 75, 80, 85],
            'regressor__max_depth': [5, 10, 12, 13, 14, 15, None]
        }
    },
    "RandomForest_SEW_Ze_rimedZ_rimedV_skew": {
        "features": ["SEW", "Ze", "rimed_peak_Z", "rimed_peak_v", "skewness"],
        "pipeline": Pipeline([
            ('scaler', RobustScaler()),
            ('regressor', RandomForestRegressor(random_state=42, n_jobs=-1))
        ]),
        "param_grid": {
            'regressor__n_estimators': [7, 17, 24, 25, 26, 28, 30, 35, 50, 75, 80, 85],
            'regressor__max_depth': [5, 10, 12, 13, 14,15,  None]
        }
    },
    "GradientBoosting_SEW_Ze_rimedZ_rimedV_skew_sw": {
        "features": ["SEW", "Ze", "rimed_peak_Z", "rimed_peak_v", "skewness", "sw"],
        "pipeline": Pipeline([
            ('scaler', RobustScaler()),
            ('regressor', GradientBoostingRegressor(random_state=42))
        ]),
        "param_grid": {
           # 'regressor__n_estimators': [7, 10, 50, 100, 200, 250, 280, 300, 310]        
         'regressor__n_estimators': [7, 10, 50, 100, 200, 250, 280],
            'regressor__learning_rate': [0.05, 0.08, 0.1],
            'regressor__max_depth': [2, 3, 4]
        }
    },
    "MLP_SEW_Ze_rimedZ_rimedV_skew_sw": {
        "features": ["SEW", "Ze", "rimed_peak_Z", "rimed_peak_v", "skewness", "sw"],
        "pipeline": Pipeline([
            ('scaler', RobustScaler()),
            ('regressor', MLPRegressor(random_state=42, max_iter=500, early_stopping=True))
        ]),
        "param_grid": {
            'regressor__hidden_layer_sizes': [(2,), (3,), (8,), (10,), (20,), (10,2), (10,8), (10,10), (11,11), (12,12)],
            'regressor__alpha': [0.0001, 0.001, 0.005, 0.006]
        }
    }
}

def select_slowest_node(data_cont):
    """select the fastest-falling nodes from a peaktree data container

    Args:
        data_cont: peakTree data container

    Returns:
        data_container with selected indices in ``var`` of shape ``(time, range)``
    """

    new_cont = {**data_cont}
    var = np.empty(data_cont['var'].shape, dtype=int)
    var[:] = -1
    for index, tree in np.ndenumerate(data_cont['var']):
        if tree:
            slowest = max([x['v'] for x in tree.values()])
            nodes = list(filter(lambda n: n['v'] == slowest, tree.values()))
        else: nodes = []
        if nodes:
            nodes.sort(key=lambda n: n['id'])
            if len(nodes) > 1:
                pass
                # print(index, nodes)
            # print(index, len(nodes))
            # print(k, ' filtered nodes ', len(nodes), [(e['id'], e['z'], e['v']) for e in nodes])
            var[index] = nodes[0]['id']

    new_cont['var'] = var
    new_cont['mask'] = (var == -1)
    new_cont['name'] = 'selected index'
    new_cont['dimlabel'] = ['time', 'range']
    new_cont['var_unit'] = ''
    return new_cont

def air_density_correction(MDV, pressure="standard", temperature="standard"):
    """"correcting fall velocities with respect to air density.
    Per default, the standard atmosphere is used for correction, but for pressure, also a vector containing
    p values can be supplied.
    Args
       MDV: xarray DataArray of velocities to be corrected and "range" coordinate is the range in m
       **pressure: if set to "standard" use standard atmospheric pressure gradient to correct MDV
         """
    g = 9.80665  # gravitational acceleration
    R = 287.058  # specific gas constant of dry air

    def get_density(pressure, temperature):
        R = 287.058
        density = pressure / (R * temperature)
        return density

    def cal(p0, t0, L, h0, h1):
        if L != 0:
            t1 = t0 + L * (h1 - h0)
            p1 = p0 * (t1 / t0) ** (-g / L / R)
        else:
            t1 = t0
            p1 = p0 * math.exp(-g / R / t0 * (h1 - h0))
        return t1, p1

    def isa(altitude):
        """international standard atmosphere
        numbers from https://en.wikipedia.org/wiki/International_Standard_Atmosphere
        code: https://gist.github.com/buzzerrookie/5b6438c603eabf13d07e"""

        L = [-0.0065, 0]  # Lapse rate in troposphere, tropopause
        h = [11000, 20000]  # height of troposphere, tropopause
        p0 = 108900  # base pressure
        t0 = 292.15  # base temperature, 19 degree celsius
        prevh = -611
        if altitude < 0 or altitude > 20000:
            AssertionError("altitude must be in [0, 20000]")
        for i in range(0, 2):
            if altitude <= h[i]:
                temperature, pressure = cal(p0, t0, L[i], prevh, altitude)
            else:
                t0, p0 = cal(p0, t0, L[i], prevh, h[i])
                prevh = h[i]
        density = get_density(pressure, temperature)
        return pressure, density, temperature

    if pressure == "standard" and temperature == "standard":
        d = [isa(range)[1] for range in list(MDV.range.values)]

    elif pressure == "standard" and temperature != "standard":
        p = [isa(range)[0] for range in list(MDV.range.values)]
        t = temperature
        d = [get_density(pi, ti) for pi, ti in (p, t)]

    elif temperature == "standard" and pressure != "standard":
        t = [isa(range)[2] for range in list(MDV.range.values)]
        p = pressure
        d = [get_density(pi, ti) for pi, ti in (p, t)]

    # Vogel and Fabry, 2018, Eq. 1
    rho_0 = 1.2  # kg per m^3
    corr_fac = [np.sqrt(di / rho_0) for di in d]
    MDV_corr = MDV.values * np.asarray(corr_fac)

    return MDV_corr

def compute_width(spectra, vel, **kwargs):
    """
    wrapper for width_fast; compute Doppler spectrum edge width
    Args:
        spectra: spectra array
        vel: Doppler velocity array
        **kwargs: To be passed on to self.width_fast:
            thresh_1, thresh_2
    Returns:

    """
    spectra[np.isnan(spectra)] = 0.0
    widths_array = width_fast(spectra, **kwargs)
    vel_res = abs(np.nanmedian(np.diff(vel)))
    width = vel_res*widths_array
    np.putmask(width, (width < 0), np.nan)

    return width
def width_fast(spectra, **kwargs):
    """
    implementation without loops; compute Doppler spectrum edge width

    Args:
        spectra (np.ndarray): 3D array of time, height, velocity of Doppler spectra in linear units

    Returns:
        2D array of widths (measured in number of bins, has to be multiplied by Doppler velocity resolution)

    """
    # define the threshold above which edges are found as the larger one of either
    # 0.05% of the peak reflectivity, or the minimum of the spectrum + 6 dBZ
    thresh_1 = 6 if not 'thresh1' in kwargs else kwargs['thresh1']
    thresh_2 = 0.0005 if not 'thresh2' in kwargs else kwargs['thresh2']
    bin_number = spectra.shape[2]

    thresh = np.maximum(thresh_2*np.nanmax(spectra, axis=2), np.nanmin(spectra, axis=2) * 10**(thresh_1/10))
    # find the first bin where spectrum is larger than threshold
    first = np.argmax(spectra > np.repeat(thresh[:, :, np.newaxis], bin_number, axis=2), axis=2)
    # same with reversed view of spectra
    last = bin_number - np.argmax(spectra[:, :, ::-1] > np.repeat(thresh[:, :, np.newaxis], bin_number, axis=2),
                                  axis=2)

    width = last - first
    np.putmask(width, width==512, -999)
    return width

name_map = {
    "MLP_SEW_Ze_rimedZ_rimedV_skew_sw": "model 1 (Multilayer Perceptron)",
    "GradientBoosting_SEW_Ze_rimedZ_rimedV_skew_sw": "model 2 (Gradient Boosting Regressor)",
    "RandomForest_SEW_Ze_rimedZ_rimedV": "model 3 (Random Forest I)",
    "RandomForest_SEW_Ze_rimedZ_rimedV_skew": "model 4 (Random Forest II)"
}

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
    ax.scatter(y_test, y_pred_test, alpha=0.6, color='crimson', s=100) #label=f'R2={r2_test:.3f}\nMSE={mse_test:.3f}')
    ax.plot([0, 1], [0, 1], color='black', label='y=x')
    ax.plot(line_x, line_y, color='blue', linestyle='--', label=f'Fit: y={slope:.2f}x + {intercept:.2f}')
    ax.set_xlim(0, 0.9)
    ax.set_ylim(0, 0.9)
    ax.set_xlabel("FR$_{VISSS}$", fontsize=14, fontweight='bold')
    ax.set_ylabel("Predicted FR", fontsize=14, fontweight='bold')
   # ax.set_title(f"{model_name} using {features}")
    ax.tick_params(axis='both',labelsize=12)
    title = name_map.get(model_name, model_name)  # fallback: keep cryptic name if not in map
    ax.set_title(title, fontsize=18, fontweight='bold')
    ax.legend()
    fig.savefig(os.path.join(save_dir, "test_set_scatter.png"), dpi=300, bbox_inches='tight')
    plt.savefig(
        f"results_pipeline/test_set_scatter_refined_{model_name}.pdf",
        dpi=300,             # dpi is ignored for vector formats, but good fallback
        bbox_inches="tight"  # trims excess white space
    )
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
    ax.scatter(y_train, y_pred_train, alpha=0.6, color='crimson', s=100)#, label=f'R2={r2_train:.3f}\nMSE={mse_train:.3f}')
    ax.plot([0, 1], [0, 1], color='black')
    ax.set_xlim(0, 0.9)
    ax.set_ylim(0, 0.9)
    ax.set_xlabel("FR$_{VISSS}$", fontsize=14, fontweight='bold')
    ax.set_ylabel("Predicted FR", fontsize=14, fontweight='bold')
    #ax.set_title(f"{model_name} using {features}")
    ax.tick_params(axis='both',labelsize=12)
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

# --- 2. Refinement: run tighter/wider GridSearchCV on candidates ---

def refine_models(subset, candidate_models, results_dir):
    for model_name, config in candidate_models.items():
        features = config["features"]
        print(f"Refining model: {model_name} with features {features}")
            # exclude nan time steps (filter out any time steps where any variable has NaN values)
        if "rimed_peak_Z" in features:
             subset_2 = subset.where(subset["rimed_peak_Z"]>-15)
        else:
             subset_2 = copy.deepcopy(subset)
    
        data_set = subset_2[features + ["matching FR"]].to_array()
        mask = np.any(np.isnan(data_set), axis=0)
        cleaned_ds = subset_2.sel(time=~mask)


        # --- 1. Select features for this candidate ---
        X_subset = cleaned_ds[features]
        y = cleaned_ds['matching FR']
        # Convert X and y to numpy for use with sklearn
        X_np = X_subset.to_array().values.transpose((1, 0))  # Transpose to align dimensions correctly
        y_np = y.values

        # --- 2. Train-test split (same params as before for consistency) ---
        X_train, X_test, y_train, y_test = train_test_split(
            X_np, y_np, test_size=0.25, random_state=42, shuffle=True
        )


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
    
            # --- 3. Grid search ---
        grid = GridSearchCV(
            config["pipeline"],
            config["param_grid"],
            scoring='r2',
            cv=KFold(n_splits=4, shuffle=True, random_state=42),
            n_jobs=-1,
            verbose=2
        )
        grid.fit(X_train, y_train)

        # --- 4. Save results ---
        save_dir = os.path.join(results_dir, "refined_candidates", model_name)
        #os.makedirs(save_dir, exist_ok=True)
        
        evaluate_and_save(grid.best_estimator_, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test, save_dir=save_dir, model_name=model_name, features=features)

        #joblib.dump(grid.best_estimator_, os.path.join(save_dir, "refined_model.joblib"))
        
        #with open(os.path.join(save_dir, "metrics.txt"), "w") as f:
        #    if hasattr(grid.best_estimator_, 'get_params'):
        #        f.write(f"Best Params: {grid.best_estimator_.get_params()}\n")
        #print(f"Saved refined model for {model_name} in {save_dir}")


# --- 3. Application & validation: case study plots ---
def apply_candidate_models_to_case(dataset, radar_data, candidate_models, results_dir, year, month, day, clip=None, site='site'):
    from scipy import ndimage as ndi

    def nanmean_filter(data, size=3):
        mask = np.isnan(data)
        filled = np.where(mask, 0, data)
        conv_data = ndi.uniform_filter(filled, size=size, mode='nearest')
        conv_mask = ndi.uniform_filter((~mask).astype(float), size=size, mode='nearest')
        with np.errstate(invalid='ignore', divide='ignore'):
            result = conv_data / conv_mask
        result[conv_mask == 0] = np.nan
        return result

    for model_name, config in candidate_models.items():
        features = config["features"]
        combination_name = "_".join(features)
        model_dir = os.path.join(results_dir, "refined_candidates", model_name)
        pipeline = joblib.load(os.path.join(model_dir, "refined_model.joblib"))

        feature_array = dataset[features].to_array().values
        flattened_data = feature_array.reshape(feature_array.shape[0], -1).T
        valid_mask = ~np.isnan(flattened_data).any(axis=1)
        valid_data = flattened_data[valid_mask]
        predictions = pipeline.predict(valid_data)
        all_predictions = np.full(flattened_data.shape[0], np.nan)
        all_predictions[valid_mask] = predictions
        reshaped_predictions = all_predictions.reshape(feature_array.shape[1], feature_array.shape[2])

        # NaN-robust smoothing
        mask = ~np.isnan(reshaped_predictions)
        selem = np.ones((3,3), dtype=bool)
        mask_closed = ndi.binary_closing(mask, structure=selem)
        mask_opened = ndi.binary_opening(mask_closed, structure=selem)
        #mask_clean = remove_small_objects(mask_opened, min_size=5)
        mask_clean = mask_opened

        FR_smoothed = nanmean_filter(reshaped_predictions, size=3)
        filled = reshaped_predictions.copy()
        to_fill = mask_clean & ~np.isfinite(reshaped_predictions)
        filled[to_fill] = FR_smoothed[to_fill]
        #FR_smoothed = reshaped_predictions #nanmean_filter(reshaped_predictions, size=3)

        # plot
        fig, ax = plt.subplots(figsize=(12, 5))
        mesh = ax.pcolormesh(radar_data.time, radar_data.range/1000., reshaped_predictions.T, vmin=0.3, vmax=0.9)
        fig.colorbar(mesh, label='predicted FR')
        ax.set_title(f'{model_name} (refined) - {year}-{month}-{day}')
        if clip is not None:
            if "time" in clip:
                ax.set_xlim(clip["time"])
            if "range" in clip:
                ax.set_ylim(clip["range"])
        #ax.set_ylim(0, 6)
        fig.savefig(os.path.join(model_dir, f'case_study_{year}{month}{day}_refined.png'))
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(12, 5))
        mesh = ax.pcolormesh(radar_data.time, radar_data.range/1000., filled.T, vmin=0., vmax=0.6)
        fig.colorbar(mesh, label='predicted FR')
        ax.set_title(f'{model_name} (refined) - {year}-{month}-{day}')
        if clip is not None:
            if "time" in clip:
                ax.set_xlim(clip["time"])
            if "range" in clip:
                ax.set_ylim(clip["range"])
        #ax.set_ylim(0, 6)
        fig.savefig(os.path.join(model_dir, f'case_study_{site}_{year}{month}{day}_refined_smoothed.png'))
        plt.close(fig)


training_data = load_data('/path/to/combined_files_for_ANN_training_0725/*peaktree_500m_modified.nc')
subset = training_data
#subset = subset.where((training_data.SEW < 4) & (np.log10(training_data.EDR) < -5) & (training_data.Ze > -20))
subset = subset.where(abs(subset["kurtosis"])<10)
#subset = subset.where(subset["SEW"]>0)
subset = subset.where((np.log10(subset.EDR) < -4) & (subset.Ze > -5))
subset = subset.where(subset["SEW"] < 10)

refine_models(subset, candidate_models, results_dir='results_pipeline/')


# Drop NaNs and trigger computation
fr = subset["matching FR"].dropna(dim="time").compute()

fig, ax = plt.subplots(figsize=(6, 4))
ax.hist(fr, bins=50)
ax.set_title("Histogram of matching FR")
ax.set_xlabel("matching FR")
ax.set_ylabel("Count")

fig.tight_layout()
fig.savefig("hist_matching_FR.png", dpi=300)
plt.close(fig)


fig, ax = plt.subplots(figsize=(6, 4))
ax.hist(fr, bins=50)
ax.set_yscale("log")
ax.set_title("Histogram of matching FR (log count)")
ax.set_xlabel("matching FR")
ax.set_ylabel("Count")

fig.tight_layout()
fig.savefig("hist_matching_FR_logcount.png", dpi=300)
plt.close(fig)

m = subset["matching M"].dropna(dim="time").compute()

fig, ax = plt.subplots(figsize=(6, 4))
ax.hist(m, bins=50)
ax.set_title("Histogram of matching M")
ax.set_xlabel("matching M")
ax.set_ylabel("Count")

fig.tight_layout()
fig.savefig("hist_matching_M.png", dpi=300)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 4))
ax.hist(m, bins=50)
ax.set_yscale("log")
ax.set_title("Histogram of matching M (log count)")
ax.set_xlabel("matching M")
ax.set_ylabel("Count")

fig.tight_layout()
fig.savefig("hist_matching_M_logcount.png", dpi=300)
plt.close(fig)