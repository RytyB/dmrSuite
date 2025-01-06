import os
import numpy as np 
import scipy.fft as fft
from .. import brukerHeader
from .. import readBrukerFid

def reconMrs(path_to_scan:str, write_ppm=False, write_all_axes=False, boxCar=None, normalize=True):
    ''' December 17, 2024
    reconMrs(path_to_scan:str, kwarg, write_ppm=False, boxCar=None, normalize=True)
        Quality of life function which takes an MRS experiment and produces the spectrum and optional ppm axis. 

    Inputs:
        - path_to_scan    -- string with path to scan directory
        - write_ppm       -- whether or not to also output freq offset axis in ppm as ndarray
        - write_all_axes  -- optionally write ppm_axis and taxis
        - boxCar          -- number of bins for box car average to apply over time series spectra
        - normalize       -- whether or not to normalize all spectra to the tallest element
    Outputs:
        - fid             -- ndarray with shape (N_Repetitions, Fid_Size)
        (OPT) ppm_axis    -- ndarray with shape (Fid_Size,)
        (OPT) taxis       -- ndarray with units of seconds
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
            specs[i,:] = fft.fftshift(spec)
    else:
        specs = fft.fft(fids)
        specs = fft.fftshift(specs)

    if boxCar is not None:
        n_reps = method.PVM_NRepetitions
        bin_size = n_reps / boxCar
        assert (n_reps % boxCar == 0), f'{n_reps} reps / {boxCar} bins = {bin_size}'
        bin_size = int(bin_size)
        
        avgd = np.zeros([boxCar, fid_size], dtype=complex)
        for j in range(boxCar):
            start = bin_size*j
            stop = bin_size*(j+1)
            avgd[j,:] = np.mean( specs[start:stop,:], axis=0 )

        specs = avgd
        tr = method.PVM_RepetitionTime
        bin_width = bin_size*tr/1000
        bin_lefts = np.arange(0, tr*n_reps/1000, bin_width)
        taxis = bin_lefts + 0.5*bin_width

    specs = np.abs(specs)
    if normalize:
        specs = specs / np.max(specs)

    if write_all_axes:
        if boxCar is None:
            # Calculate taxis for the first time
            tr = method.PVM_RepetitionTime
            n_reps = method.PVM_NRepetitions
            taxis = np.arange(0, tr*n_reps/1000, tr/1000)
        return specs, ppm_axis, taxis
    elif write_ppm:
        return specs, ppm_axis
    else:
        return specs 
