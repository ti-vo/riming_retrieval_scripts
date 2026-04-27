import os.path
import glob
import random
import xarray as xr
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import datetime as dt
import sys
sys.path.append('../../larda/')
import pyLARDA
larda = pyLARDA.LARDA().connect('hyytiala', build_lists=True)

# function definitions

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
    widths_array = width_fast(spectra, **kwargs)
    vel_res = abs(np.median(np.diff(vel)))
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

range_level = 500  # m.a.s.

# 1 ) reading in in-situ data and computing rime mass fraction
in_situ_data = glob.glob('/path/to/visss-retrieval/rime_fraction_*.nc')
visss_data = xr.open_mfdataset(in_situ_data)


dates_to_process = np.unique(pd.to_datetime(visss_data.time.values).date)
dates_to_process.sort()
for d in dates_to_process:
    print(f'processing {d}...')

    categorize_string = d.strftime("%Y%m%d")
    slice_string = d.strftime("%Y-%m-%d")
    rpg_string = d.strftime("%y%m%d")

    outfile_name = f'/path/to/{categorize_string}_peaktree_with_T_LWP_{range_level}m'
    if not os.path.exists(outfile_name + '.nc'):
        try:
            edr = xr.open_mfdataset(f'/path/to/EDR/{slice_string}T*.nc')
        except OSError:
            print(f'probably no EDR files for {d}')
            continue
        try:
            trees = larda.read("peakTree", "tree", [dt.datetime(d.year, d.month, d.day, 0, 0),
                                                dt.datetime(d.year, d.month, d.day, 23, 59, 59)], [range_level])
            trees2 = larda.read("peakTree", "tree", [dt.datetime(d.year, d.month, d.day, 0, 0),
                                                    dt.datetime(d.year, d.month, d.day, 23, 59, 59)], [0, 1500])
        except AssertionError:
            print(f'no peakTree files for {d}')
        print(f'peakTree range: {trees["rg"]}m')
        liquid_index = pyLARDA.peakTree.select_liquid_node(trees, LDR_thresh=-20)
        columnar_index = pyLARDA.peakTree.select_columnar_ice(trees, LDR_thresh=-20, Z_thresh=5)
        rimed_index = pyLARDA.peakTree.select_rimed_node(trees)
        slowest_node = select_slowest_node(trees)
        no_nodes = pyLARDA.peakTree.tree_to_timeheight(trees2, 'no_nodes')

        liquid_mask = liquid_index['var'] > 0
        rimed_mask = rimed_index['var'] > 0
        column_mask = (columnar_index['var'] > 0)

        rimed_v = pyLARDA.peakTree.tree_to_timeheight(trees, 'v', sel_node=rimed_index['var'])['var']
        rimed_ldr = pyLARDA.peakTree.tree_to_timeheight(trees, 'ldr', sel_node=rimed_index['var'])['var']
        rimed_z = pyLARDA.peakTree.tree_to_timeheight(trees, 'z', sel_node=rimed_index['var'])['var']
        slowest_v = pyLARDA.peakTree.tree_to_timeheight(trees, 'v', sel_node=slowest_node['var'])['var']
        #categorize = xr.open_mfdataset(
        #    f'/projekt7/remsens/data_new/site-campaign/hyytiala-fmi2/cloudnet_data/{categorize_string}*categorize*.nc',
        #    chunks={'time': 100, 'height': 3, 'model_time': 1, 'model_height': 1})
        visss_subset = visss_data.sel(time=slice(f'{slice_string} 00:00', f'{slice_string} 23:59:59'))
        pd_df = visss_subset.FR.to_dataframe()
        pd_df.index = pd.to_datetime(visss_subset.time.values)
        rolling_std = pd_df.rolling(window='3min', center=True).std()
        print(f'reading in radar data for {d}...')
        try:
            lv0 = xr.open_mfdataset(f'/path/to/{rpg_string}_*.LV0.nc')
            lv1 = xr.open_mfdataset(f'/path/to/{rpg_string}_*.LV1.nc')
        except:
            print(f'error when reading in rpg files for {d}')
            continue
        radar_data = lv0.assign_coords({'time': [dt.datetime.utcfromtimestamp(t + (dt.datetime(2001, 1, 1) - dt.datetime(1970, 1, 1)).total_seconds()) for t in lv0.time.values],
                                   'range': lv0.range_layers[0].values})

        assert len(radar_data.time) == len(trees['ts'])

        edr_interp = edr.EDR.interp({'time': radar_data.time, 'range': radar_data.range_layers})
        range_index = np.argmin(abs(radar_data.range.values - range_level))
        print(f'radar range: {radar_data.range[range_index].values}m')
        range_gate = radar_data.range.sel(range=range_level, method="nearest")
        vel = radar_data.velocity_vectors[0, 0].values
        DoppRes = np.nanmedian(np.diff(vel))
        print('loading Doppler spectra...')
        spectra = radar_data.doppler_spectrum[:, range_index, :]
        spectra = spectra.values
        print(f'computing widths (SEW)...')
        thresh_1 = 6
        thresh_2 = 0.00005
        widths = compute_width(spectra[:, np.newaxis, :], vel, thresh1=thresh_1, thresh2=thresh_2)
        #widths[widths > 6] = np.nan

        # time of falling correction
        print(f'time offset correction...')
        time_offsets = np.unique(radar_data.range_layers[:, range_index].values)[0] / -(lv1.v.values[:, range_index])
        #time_offsets[time_offsets > 600] = np.nan
        time_at_ground = [np.datetime64(radar_data.time[i].values + pd.Timedelta(seconds=t)) if not np.isnan(t)
                          else np.nan for i, t in enumerate(time_offsets)]
        time_at_ground_filled = [t if not np.isnan(t) else np.datetime64('1990-01-01T00:30:00') for t in time_at_ground]
        time_diff_lower_bound = np.array(time_at_ground_filled)[:, np.newaxis] - visss_subset.time.values
        time_diff_upper_bound = np.array(time_at_ground_filled)[:, np.newaxis] - (
                    visss_subset.time.values + np.timedelta64(1, 'm'))

        mask = (time_diff_lower_bound >= np.timedelta64(0, 'm')) & (time_diff_upper_bound < np.timedelta64(0, 'm'))
        result_indices = np.argmax(mask, axis=1)
        matching_FR = visss_subset.FR[result_indices]
        matching_M = visss_subset.M[result_indices]
        std_FR = np.array(rolling_std)[result_indices][:,0]
        matching_FR[~np.any(mask, axis=1)] = np.nan
        matching_M[~np.any(mask, axis=1)] = np.nan

        # cloudnet stuff
        print(f"opening cloudnet files...")
        classification = xr.open_mfdataset(
            f'/path/to/cloudnet_data/{categorize_string}*classification*.nc')
        categorize = xr.open_mfdataset(
            f'/path/to/cloudnet_data/{categorize_string}*categorize*.nc')

        print("finished")
        # temperature
        temp_interp_time = categorize.temperature.interp(model_time=radar_data.time)
        # select the lowest height (or nearest to surface)
        surface_temp = temp_interp_time.sel(model_height=temp_interp_time.model_height.min(), method="nearest")

        lwp_interp = categorize.lwp.interp(time=radar_data.time)

        melting_rain = [2, 3, 6, 7] # "bad" categories

        # Find indices of heights below or equal to range_gate
        height_mask = classification.height <= range_gate.values  # boolean array (height,)
        # Extract target_classification for those heights
        tc_below_gate = classification.target_classification[:, height_mask]  # shape: (time, n_heights)
        # Create a flag per timestep: True if any bad code is present
        flag_bad_pixel = np.any(np.isin(tc_below_gate, melting_rain), axis=1)
        # Convert to xarray DataArray to save
        flag_bad_pixel_da = xr.DataArray(
            data=flag_bad_pixel,
            coords={'time': classification.time},
            attrs={
                'note': 'True if any pixel between surface and selected range contains drizzle, rain, or melting layer'}
        )
        # Convert boolean flag to float
        flag_float = flag_bad_pixel_da.astype(float)
        # Interpolate to edr_interp.time
        flag_interp = flag_float.interp(time=edr_interp.time)
        # Convert back to boolean
        flag_interp_bool = flag_interp >= 0.1  # True if at least 10% flagged pixels after interpolation


        # create output file
        out = xr.Dataset({
            'surface_temp': xr.DataArray(data=surface_temp.values, coords={'time': radar_data.time},
                                         attrs={'note': 'ECMWF IFS temperature at lowest model height'}),
            'cloudnet_flag': xr.DataArray(data=flag_interp_bool.values,
                                          coords={'time': edr_interp.time},
                                          attrs={
                                              'note': 'True if any pixel between surface and selected range contains drizzle, rain, or melting layer'}),
            'lwp': xr.DataArray(data=lwp_interp.values, coords={'time': radar_data.time},
                                attrs={'note': 'LWP from cloudnet categorize file'}),
            'spectra': xr.DataArray(data=spectra, coords={'time': edr_interp.time, 'vel': vel}, attrs={'range (selected range gate)': trees['rg'][0]} ),
            'rimed_peak_Z': xr.DataArray(data=rimed_z[:,0], coords={'time': edr_interp.time},
                                         attrs={'range (selected range gate)': trees['rg'][0],
                                       'note': 'peakTree rimed node Ze'}),
            'rimed_peak_v': xr.DataArray(data=rimed_v[:,0]-slowest_v[:,0], coords={'time': edr_interp.time},
                                         attrs={'range (selected range gate)': trees['rg'][0],
                                                'note': 'peakTree rimed v - slowest node v'}),
            'rimed_peak_LDR': xr.DataArray(data=rimed_ldr[:,0], coords={'time': edr_interp.time},
                                         attrs={'range (selected range gate)': trees['rg'][0],
                                       'note': 'peakTree rimed node LDR'}),
            'EDR': xr.DataArray(data=edr_interp[:, range_index], coords={'time': edr_interp.time},
                                attrs={'range (selected range gate)': edr_interp.range[range_index].values,
                                       'note': 'computed for 5-min time intervals and interpolated to radar time resolution'}),
            'SEW': xr.DataArray(data=widths[:, 0], coords={'time': edr_interp.time},
                                attrs={'range': radar_data.range[range_index].values,
                                       'note': 'spectrum edge width, thresh_1 = 6, thresh_2 = 0.00005'}),
            'Ze': xr.DataArray(data=10 * np.log10(lv1.Ze[:, range_index].values), coords={'time': edr_interp.time},
                               attrs={'note': 'Ze (dBZ) from RPG LV1 file'}),
            'MDV': xr.DataArray(data=lv1.v[:, range_index].values, coords={'time': edr_interp.time},
                                attrs={'note': 'MDV from RPG LV1 file'}),
            'sw': xr.DataArray(data=lv1.width[:, range_index].values, coords={'time': edr_interp.time},
                               attrs={'note': 'spectrum width from RPG LV1 file'}),
            'kurtosis': xr.DataArray(data=lv1.kurtosis[:, range_index].values, coords={'time': edr_interp.time},
                                     attrs={'note': 'kurtosis from RPG LV1 file'}),
            'skewness': xr.DataArray(data=lv1.skewness[:, range_index].values, coords={'time': edr_interp.time},
                                     attrs={'note': 'skewness from RPG LV1 file'}),
            'time at ground': xr.DataArray(data=time_at_ground, coords={'time': edr_interp.time},
                                           attrs={'note': f'time of falling corrected using MDV closest to {range_level}m range'}),
            'time offset': xr.DataArray(data=time_offsets,coords={'time': edr_interp.time},
                                        attrs={'note': f'time correction in seconds'}),
            'matching FR': xr.DataArray(data=matching_FR, coords={'time': edr_interp.time}),
            'std_FR_3min': xr.DataArray(data=std_FR, coords={'time': edr_interp.time}),
            'matching M': xr.DataArray(data=matching_M, coords={'time': edr_interp.time}),
            'matching VISSS time':xr.DataArray(data=visss_subset.time[result_indices], coords={'time': edr_interp.time}),
        })
        out.to_netcdf(outfile_name + '.nc')

        print('saved file: ' + outfile_name + '_example_spectra+scatter.png')
