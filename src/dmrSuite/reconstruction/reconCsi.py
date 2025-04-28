import os
import numpy as np
from scipy.io import loadmat

def reconCsi(path_to_scan:str):
    ''' January 6, 2025
    readCsi(path_to_scan:str, write_all=False)
        Function read MATLAB reconstruction of csCSI into a python-useable format 
    
    Inputs:
        - path_to_scan    -- string with path to scan directory  
        - write_all       -- whether or not to also write mask array
    Outputs:
        - recon_data      -- dict object containing all parameters from MATLAB reconstruction
    '''

    # Check if we've been given path to a recon, or path to a scan directory
    if os.path.isdir(path_to_scan):
        # User provided path to scan directory
        # Look for a saved reconstruction from scanner macro
        if os.path.isfile( os.path.join(path_to_scan, 'recon_macro', 'scantime_recon_data.mat') ):
            recon_data = loadmat( os.path.join(path_to_scan, 'recon_macro', 'scantime_recon_data.mat') )
        elif os.path.isfile( os.path.join(path_to_scan, 'scantime_recon_data.mat') ):
            recon_data = loadmat( os.path.join(path_to_scan, 'scantime_recon_data.mat') )
        else:
            raise FileNotFoundError(f'No MATLAB recon was found from {path_to_scan}')

    elif os.path.isfile(path_to_scan):
        # User provided path to MATLAB recon. Try to read it in
        try:
            recon_data = loadmat(path_to_scan)
        except:
            raise FileNotFoundError(f'Could not read MATLAB data from {path_to_scan}')
    else:
        raise FileNotFoundError(f'MATLAB reconstruction couldnt be found from {path_to_scan}')
    
    kt = recon_data['kt']
    mask = np.zeros_like( kt[0,:,:,0], dtype=int )
    mask[ np.sum(np.abs(kt[0]), axis=2) > 0 ] = 1
    recon_data['mask'] = mask    

    return recon_data
