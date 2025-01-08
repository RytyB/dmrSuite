import os
import numpy as np
import scipy.fft as fft
from .. import brukerHeader

def reconCsi(path_to_scan:str, write_all=False, recon=True):
    ''' January 6, 2024
    reconCsi()

    Inputs:
        - path_to_scan

    Outputs:
        - 
    '''

    # Read in from raw data file
    if os.path.isfile(os.path.join(path_to_scan, 'rawdata.job0')):
        file_path = os.path.join(path_to_scan, 'rawdata.job0')
    else:
        raise FileNotFoundError('\tCouldnt find the raw data file aaaaaaaa')
    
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

    # Spatially encode raw data
    nth_fid = 0
    fid_size = int(method.PVM_DigNp)
    raw = np.zeros((cs_ratio*npe2,npe1, fid_size), dtype=complex)
    dig_shift = method.PVM_DigShift
    for ii in range(cs_ratio*npe2):
        for jj in range(npe1):
            if mask[ii,jj] == 1:
                fid = sig[ nth_fid*fid_size : (nth_fid+1)*fid_size ]
                raw[ii,jj,:] = np.concatenate( (fid[dig_shift:], np.zeros((dig_shift,))) )
                raw[ii,jj,0] = raw[ii,jj,0] / 2
                nth_fid += 1

    return sig