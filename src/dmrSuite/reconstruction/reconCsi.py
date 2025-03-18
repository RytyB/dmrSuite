import os
import numpy as np
from scipy.io import loadmat

from .. import brukerHeader

def reconCsi(path_to_scan:str, write_all=False):
    ''' January 6, 2025
    readCsi(path_to_scan:str, write_all=False)
        Function to parse the gibberish inside of a bruker csCSI data file. 
    
    Inputs:
        - path_to_scan    -- string with path to scan directory  
        - write_all       -- whether or not to also write mask array
    Outputs:
        - raw             -- 3D ndarray containing FIDs in k-space
        (OPT) mask        -- 2D ndarray containing the compressed sensing mask in k-space
    '''

    # Read in from raw data file
    if os.path.isfile(os.path.join(path_to_scan, 'rawdata.job0')):
        file_path = os.path.join(path_to_scan, 'rawdata.job0')
    else:
        raise FileNotFoundError('\tCouldnt find the raw data file aaaaaaaa')
    
    recon_loc = os.path.join(path_to_scan, 'recon_macro', 'scantime_recon_data.mat')
    if os.path.isfile(recon_loc):
        recon_data = loadmat(recon_loc)
        kt = recon_data['kt']
        recon = recon_data['recon_spectra']
        if write_all:
            mask = np.zeros_like( kt[0,:,:,0], dtype=int )
            mask[ np.sum(np.abs( kt[0] ), axis=2) > 0 ] = 1 
            return recon, mask, kt
        else:
            return recon
    else:
        Warning('No MATLAB reconstruction was found in data directory. Returning raw data.\nThis feature is not well validated.')

    with open(file_path, 'rb') as f:
        bruker_fid = np.fromfile(f, dtype=np.int32)
        sig = bruker_fid[::2] + 1j*bruker_fid[1::2]

    try:
        method = brukerHeader(os.path.join(path_to_scan, 'method'))
    except:
        print('\nFound the data file but not the method header. Go figure.\n')
    
    # Derive mask from header data
    npe1 = int(method.MDA_AccelMat[0])
    npe2 = int(method.MDA_AccelMat[1])
    cs_ratio = int(method.MDA_CSRatio)
    assert (npe2*cs_ratio == npe1), 'Somethings wrong with the masks matrix size :('
    mask = np.zeros( (npe2*cs_ratio,npe1) )
    for i in range(npe1*npe2):
        mask[
            int((method.MDA_PE2[i]+1)*(npe1/2)),
            int((method.MDA_PE1[i]+1)*(npe1/2))] = 1

    fid_size = int(method.PVM_DigNp)
    n_reps = method.PVM_NRepetitions
    # Handle averages
    if method.PVM_NAverages > 1:
        av_list = method.AverageList
        n_scans = method.AverageListSum
        fids = np.reshape(sig, (n_reps, n_scans, fid_size))
        
        start = 0
        new_sig = np.zeros((n_reps, npe2*npe1*fid_size,), dtype=complex)
        for i,n_avgs in enumerate(av_list):
            n_avgs = int(n_avgs)
            avgd_fid = np.mean( fids[:,start:start+n_avgs,:], axis=1 )
            new_sig[:,i*fid_size:i*fid_size+fid_size] = avgd_fid #!!!
            start += n_avgs

        sig = new_sig
    else:
        sig = np.reshape(sig, (n_reps,len(sig)//n_reps))

    # Spatially encode raw data
    raw = np.zeros((n_reps, cs_ratio*npe2,npe1, fid_size), dtype=complex)
    dig_shift = method.PVM_DigShift
    for r in range(n_reps):
        nth_fid = 0
        for ii in range(cs_ratio*npe2):
            for jj in range(npe1):
                if mask[ii,jj] == 1:
                    fid = sig[r, nth_fid*fid_size : (nth_fid+1)*fid_size ]
                    raw[r,ii,jj,:] = np.concatenate( (fid[dig_shift:], np.zeros((dig_shift,))) )
                    raw[r,ii,jj,0] = raw[r,ii,jj,0] / 2
                    nth_fid += 1

    if write_all:
        return np.squeeze(raw), mask

    return np.squeeze(raw)
