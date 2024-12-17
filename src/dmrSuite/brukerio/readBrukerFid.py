import os
import numpy as np

from . import brukerHeader

def readBrukerFid(path_to_scan:str, write_taxis=False, lb=None, phase_correct=False):
    ''' December 12, 2024
    readBrukerFid(path_to_scan:str, write_taxis=False, lb=None, phase_correct=False)
        Reads the raw MR data from a Bruker scan directory into a numpy ndarray.

    Inputs:
        - path_to_scan  -- string with path to scan directory
        - write_taxis         -- whether or not to also output time axis in ms as ndarray
        - lb            -- line broadening to be applied in Hz
        - phase_correct -- whether to phase correct to tallest spectral peak
    Outputs:
        - fid           -- ndarray with shape (N_Repetitions, Fid_Size)
        (OPT) taxis     -- ndarray with shape (Fid_Size,)

    Adapted from previous authors:
    ??/200?, Dustin Ragan
    06/2019, Keith Michel
    04/2024, Ryan Boyce
    '''

    if os.path.isfile(os.path.join(path_to_scan, 'fid')):
        file_path = os.path.join(path_to_scan, 'fid')
    elif os.path.isfile(os.path.join(path_to_scan, 'ser')):
        file_path = os.path.join(path_to_scan, 'ser')
    elif os.path.isfile(os.path.join(path_to_scan, 'rawdata.job0')):
        file_path = os.path.join(path_to_scan, 'rawdata.job0')
        print('Specified directory uses acquisition jobs. Reading data for job 0.')
    else:
        raise FileNotFoundError('\tSpecified directory does not contain recognized raw data file. Come on dude.\n')

    with open(file_path, 'rb') as f:
        bruker_fid = np.fromfile(f, dtype=np.int32)
        bruker_fid = bruker_fid[::2] + 1j * bruker_fid[1::2]

    try:
        method = brukerHeader(os.path.join(path_to_scan, 'method'))
    except:
        print('\nNo method header found in the scan directory. Why are you like this?\n')
    taxis = np.arange(0, method.PVM_DigDur, 2*method.PVM_SpecDwellTime/1000)

    fid_size = int(method.PVM_SpecMatrix[0])
    bruker_fid = np.reshape(bruker_fid, (method.PVM_NRepetitions, fid_size))

    ## Zero padding to get rid of the digital filter
    n = method.PVM_DigShift
    for f,fid in enumerate(bruker_fid):
        bruker_fid[f,:] = np.concatenate( (fid[n:], np.zeros((n,))) ) 

    if lb is not None:
        for i,fid in enumerate(bruker_fid):
            bruker_fid[i,:] = fid * np.exp(-lb*taxis/1000)
        pass 

    if phase_correct:
        import scipy.fft as fft
        bound = 0.5 * method.PVM_SpecSWH
        interval = method.PVM_SpecSWH / fid_size
        freq_ax = np.arange( -bound, bound, interval )

        for j,fid in enumerate(bruker_fid):
            spec = fft.fft(fid)
            spec = fft.fftshift(spec)
            max_freq_loc = np.argmax(spec)
            max_freq = freq_ax[max_freq_loc]

            fid = fid * np.exp(- 1j* (2*np.pi*max_freq*taxis/1000))
            const = np.angle(np.max(fid))
            bruker_fid[j,:] = fid * np.exp(-1j * const)

    bruker_fid = np.squeeze(bruker_fid)

    if write_taxis:
        return bruker_fid, taxis
    else:
        return bruker_fid
    