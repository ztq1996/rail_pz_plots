import qp
import numpy as np
import pandas as pd
from rail.core.data import TableHandle
import pandas as pd
from rail.core.stage import RailStage
DS = RailStage.data_store
DS.__class__.allow_overwrite = True


# method_list = ['tpz', 'cmnn', 'gpz', 'bpz', 'dnf', 'fzboost', 'knn']
method_list = ['knn', 'tpz', 'cmnn', 'gpz', 'bpz', 'dnf', 'fzboost', 'lephare']

# catalog_filename  = '/sdf/data/rubin/shared/pz/data/on_sky/dp1_v29.0.0_gold_all.hdf5'
# catalog_filename  = '/sdf/data/rubin/shared/pz/data/on_sky/dp1_v29.0.0_gold_Rubin_SV_38_7.hdf5'
# catalog_filename  = '/sdf/data/rubin/shared/pz/data/on_sky/dp1_v29.0.0_gold_ecdfs_edfs_sv95.hdf5'
# catalog_filename  = '/sdf/data/rubin/shared/pz/data/on_sky/dp1_v29.0.0_gold_ecdfs_edfs_sv95.hdf5'
catalog_filename = './data/dp1_matched_v4_test.hdf5'

# output_filename = '/sdf/data/rubin/shared/pz/projects/dp1/data/gold_baseline/dp1_all/dp1_v29.0.0_gold_photoz_cat.parquet'
# output_filename = './rail_project_root/projects/dp1/data/gold_dp1_optimize_4band/dp1_sv38/dp1_v29.0.0_gold_Rubin_SV_38_7_photoz_cat.parquet'
output_filename = './rail_project_root/projects/dp1/data/gold_dp1_optimize/dp1_6band/dp1_v29.0.0_gold_ecdfs_edfs_sv95_photoz_cat.parquet'
# output_filename = './rail_project_root/projects/dp1/data/gold_dp1_paper'



catalog = DS.read_file('catalog', TableHandle, catalog_filename)

catalog_id = catalog.data['objectId']
df_fresh = pd.DataFrame({'objectId':catalog_id})

n_obj = len(catalog_id)

for method in method_list:
    print(f'reading {method} into qp file')
    # filename = f'/sdf/data/rubin/shared/pz/projects/dp1/data/gold_baseline/dp1_all/output_estimate_{method}.hdf5'
    # filename = f'./rail_project_root/projects/dp1/data/gold_dp1_optimize_4band/dp1_sv38/output_estimate_{method}.hdf5'
    filename = f'./rail_project_root/projects/dp1/data/gold_dp1_optimize/dp1_6band/output_estimate_{method}.hdf5'
    
    qp_ens = qp.read(filename)

    if qp_ens.npdf != n_obj:
        print('shape of photo-z output does not match object ID, skipping')
        continue
    
    print(f'compute {method} stats')
    try:
        median = qp_ens.median()
        df_fresh[f'{method}_z_median'] = median
        print(f'median done for {method}')
    except:
        print(f'median failed for {method}')
    try:
        mean = qp_ens.mean()
        df_fresh[f'{method}_z_mean'] = mean
        print(f'mean done for {method}')    
    except:
        print(f'mean failed for {method}')    
    try:
        mode = qp_ens.mode(np.linspace(0,3,301))
        df_fresh[f'{method}_z_mode'] = mode
        print(f'mode done for {method}')    
    except:
        print(f'mode failed for {method}')    
    try:
        q2p5 = qp_ens.ppf(0.025)
        q97p5 = qp_ens.ppf(0.975)
        df_fresh[f'{method}_z_err95_low'] = q2p5
        df_fresh[f'{method}_z_err95_high'] = q97p5
        print(f'2sigma done for {method}')    
    except:
        print(f'2sigma failed for {method}')    
    try:
        q16 = qp_ens.ppf(0.16)
        q84 = qp_ens.ppf(0.84)
        df_fresh[f'{method}_z_err68_low'] = q16
        df_fresh[f'{method}_z_err68_high'] = q84
        print(f'1sigma done for {method}')
    except:
        print(f'1sigma failed for {method}')

df_fresh.to_parquet(output_filename)