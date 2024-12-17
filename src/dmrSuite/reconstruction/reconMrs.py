import os
import numpy as np 
import scipy.fft as fft
from .. import brukerHeader
from .. import readBrukerFid

def reconMrs(path_to_scan:str, write_ppm=False, boxCar=None, normalize=True):
    ''' December 17, 2024
    reconMrs(path_to_scan:str, kwarg, write_ppm=False, boxCar=None, normalize=True)
        Quality of life function which takes an MRS experiment and produces the spectrum and optional ppm axis. 

    Inputs:
        - path_to_scan  -- string with path to scan directory
        - write_ppm     -- whether or not to also output freq offset axis in ppm as ndarray
        - boxCar        -- bin width of box car average to apply over time series spectra
        - normalize     -- whether or not to normalize all spectra to the tallest element
    Outputs:
        - fid           -- ndarray with shape (N_Repetitions, Fid_Size)
        (OPT) ppm_axis  -- ndarray with shape (Fid_Size,)
    '''

    if not os.path.isfile(os.path.join(path_to_scan, 'fid')):
        raise FileNotFoundError('\tSpecified directory does not contain a fid file. Try readBrukerFid?\n')

    try:
        method = brukerHeader(os.path.join(path_to_scan, 'method'))
    except:
        print('\nNo method header found in the scan directory. Why are you like this?\n')

    # Make the ppm_axis
    fid_size = method.PVM_DigNp
    bound = 0.5 * method.PVM_SpecSW
    interval = method.PVM_SpecSW / fid_size
    ppm_axis = np.arange(-bound, bound, interval)

    # Fourier transform FIDs into spectra
    fids = readBrukerFid(path_to_scan)
    specs = np.zeros_like(fids)

    if len(np.shape(fids)) > 1:
        for i,fid in enumerate(fids):
            spec = fft.fft(fid)
            spec = fft.fftshift(spec)
            specs[i,:] = np.abs(spec)
    else:
        specs = fft.fft(fids)
        specs = fft.fftshift(specs)
        specs = np.abs(specs)
    
    if normalize:
        specs = specs / np.max(specs)

    if write_ppm:
        return specs, ppm_axis

    return specs