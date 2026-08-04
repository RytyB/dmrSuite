import numpy as np
import time
from scipy.optimize import least_squares
from multiprocessing import Pool

from scipy.stats import norm
from scipy.special import voigt_profile


class fidFit:
    ''' December 17, 2024

    Attributes
    ----------
    popt: An ndarray vector of the fitted parameters
    taxis: The same as the input freq_axis array
    n_peaks: The same as the n_peaks input
    fid: The optimized fid curve

    Methods
    -------
    __init__(taxis, data, n_peaks=1, n_fits=1, n_proc=1, guess=None, LB=None, UB=None, verbose=0)
        - taxis and data must have same shape, but data may be complex
        - guess, LB, and UB should have the shape n_peaks*4
        - verbose=0 prints nothing. verbose=1 prints fitting runtime. verbose=2 prints for each call to least_squares

    fidFunc(parms, taxis)
    printPopt(col_width=20)
    '''
    
    def __init__(self, taxis, data, n_peaks=1, n_fits=1, n_proc=1, guess=None, LB=None, UB=None, verbose=0):

        # Initialize dictionary object to hold fitting parameters for readability
        fitDict = {}
        fitDict['func'] = reduceInputs(self.fidFunc, taxis)
        fitDict['data'] = data
        fitDict['verbose'] = verbose
        parms = 0.5 * np.ones( (4*n_peaks,) )
        if guess is not None:
            assert len(guess) == len(parms), f'\nNeed a better guess bro. Shape of guess: {np.shape(guess)}, fit parameters {np.shape(parms)}\n' 
            fitDict['guess'] = guess
        else:
            fitDict['guess'] = parms
        if LB is not None:
            assert len(LB) == len(parms), f'\nNeed a better bound bro. Shape of guess: {np.shape(LB)}, fit parameters {np.shape(parms)}\n' 
            fitDict['LB'] = LB
        else:
            fitDict['LB'] = np.zeros_like(parms)
        if UB is not None:
            assert len(UB) == len(parms), f'\nNeed a better bound bro. Shape of guess: {np.shape(UB)}, fit parameters {np.shape(parms)}\n' 
            fitDict['UB'] = UB
        else:
            fitDict['UB'] = np.Inf * np.ones_like(parms)
          
        # Parallelization. Each fit algorithm can happen on its own core.
        if fitDict['verbose'] > 0:
            start_time = time.time()
            print(f'Beginning {n_fits} fits on {n_proc} core(s)...')
        with Pool(n_proc) as p:
            left_to_fit = [fitDict for _ in range(n_fits)]
            all_fits = p.map(fittingFunction, left_to_fit)

        errors = [pair[1] for pair in all_fits]
        popt_loc = np.argmin(errors)
        self.popt = all_fits[popt_loc][0]
        
        # Now use self.popt to initialize whatever attributes you think would be useful      
        self.taxis = taxis
        self.n_peaks = n_peaks
        self.fid = self.fidFunc(self.popt, taxis)  

        if fitDict['verbose'] > 0:
            elapsed_time = time.time() - start_time
            print(f'Fitting success after {elapsed_time/60:.2f} min.')
        return

    def fidFunc(self, parms, taxis):
        ''' December 19, 2024
        fidFunc(parms, taxis)
            Fid with multiple spectral components

        Inputs:
        parms: List of length (n_peaks * 4)
            The order of the vector is (Fid 0 Amp, Fid 0 T2*, Fid 0 Freq, Fid 0 Phase, ... )
        taxis: ndarray containing the time over which the Fid plays out. Unit agnostic. 
        '''
        assert len(parms) % 4 == 0, f'\nEach spectral peak requires four parameters. Shape of input: {np.shape(parms)}\n'
        n_peaks = len(parms) // 4

        fid = np.zeros_like(taxis, dtype=complex)
        for i in range(n_peaks):
            j=i*4
            fid = fid + parms[j] * np.exp(-taxis/parms[j+1]) * np.exp(1j*(2*np.pi*parms[j+2]*taxis + parms[j+3]))
        return fid

    def printPopt(self, col_width=20):
        for i in range(self.n_peaks):
            j = 4*i
            print(f'Peak {i} Parameters')
            print(f'  Amp_{i:<{col_width}.0f}-----{self.popt[j]:>{col_width}.3f}')
            print(f'  T2*_{i:<{col_width}.0f}-----{self.popt[j+1]:>{col_width}.3f}')
            print(f'  Frq_{i:<{col_width}.0f}-----{self.popt[j+2]:>{col_width}.3f}')
            print(f'  Phi_{i:<{col_width}.0f}-----{self.popt[j+3]:>{col_width}.3f}')
        return
    

class specFit:
    ''' December 17, 2024

    Attributes
    ----------
    popt: An ndarray vector of the fitted parameters
    freq_axis: The same as the input freq_axis array
    n_peaks: The same as the n_peaks input
    spec: The optimized spectral function

    Methods
    -------
    __init__(freq_axis, data, n_peaks=1, n_fits=1, n_proc=1, peak_profile='gauss', guess=None, LB=None, UB=None, verbose=0)
        - freq_axis and data must have same shape
        - peak_profile can be one of the following: 'gauss', 'lorentz', or 'voigt'
        - guess, LB, and UB should have the proper shapes for the given peak_profile
        - verbose=0 prints nothing. verbose=1 prints fitting runtime. verbose=2 prints for each call to least_squares

    voigt_wrapper(parms, freq_axis)
    gauss_wrapper(parms, freq_axis)
    lorentz_wrapper(parms, freq_axis)
    printPopt(col_width=20)
    '''
    def __init__(self, freq_axis, data, n_peaks=1, n_fits=1, n_proc=1, peak_profile='gauss', guess=None, LB=None, UB=None, verbose=0):
        
        self.freq_axis = freq_axis
        self.n_peaks = n_peaks
        self.peak_profile = peak_profile

        # Initialize dictionary object to hold fitting parameters
        fitDict = {}
        fitDict['data'] = data
        fitDict['verbose'] = verbose
        
        if guess is None:
            if peak_profile == 'gauss' or peak_profile == 'lorentz':
                guess = np.ones((n_peaks*3 + 1,))
            else:
                raise Exception('\nVoigt lineshape not set up yet!\n')
        fitDict['guess'] = guess
        
        if UB is None:
            UB = np.ones_like(guess) * np.Inf
        fitDict['UB'] = UB

        if LB is None:
            LB = np.zeros_like(guess)
        fitDict['LB'] = LB

        if peak_profile == 'gauss':
            fitDict['func'] = reduceInputs(self.gauss_wrapper, freq_axis)
        elif peak_profile == 'lorentz':
            fitDict['func'] = reduceInputs(self.lorentz_wrapper, freq_axis)
        elif peak_profile == 'voigt':
            fitDict['func'] = reduceInputs(self.voigt_wrapper, freq_axis)
        else:
            raise Exception(f'\npeak_profile must be either \"gauss\", \"lorentz\", or \"voigt\". \"{peak_profile}\" was given.\n')

        # Parallelization. Each fit algorithm can happen on its own core
        if fitDict['verbose'] > 0:
            start_time = time.time()
            print(f'Beginning {n_fits} fits on {n_proc} core(s)...')
        with Pool(n_proc) as p:
            left_to_fit = [fitDict for _ in range(n_fits)]
            all_fits = p.map(fittingFunction, left_to_fit)

        errors = [popt_n_score[1] for popt_n_score in all_fits]
        popt_loc = np.argmin(errors)
        self.popt = all_fits[popt_loc][0]
        
        # Now use self.popt to initialize whatever attributes you think would be useful      
        self.spec = fitDict['func'](self.popt)
        if peak_profile == 'lorentz':
            self.peaks = self.lorentz_wrapper(self.popt, freq_axis, ind_peaks=True)
        elif peak_profile == 'gauss':
            self.peaks = self.gauss_wrapper(self.popt, freq_axis, ind_peaks=True)

        if fitDict['verbose'] > 0:
            elapsed_time = time.time() - start_time
            print(f'Fitting success after {elapsed_time/60:.2f} min.')
        return
    
    def voigt_wrapper(self, parms, freq_axis):
        ''' December 19, 2024
        voigt_wrapper(parms, freq_axis)
            The convolution of gaussian and lorentzian line shapes

        Inputs:
        parms: List of length (n_peaks * 4) + 1
            The order of the vector is (Peak 0 Max, Peak 0 Center Loc, Peak 0 Gauss STD, Peak 0 Lorentz FWHM, ... , Noise Floor )
        freq_axis: ndarray containing the frequencies over which the peak should be plotted. Unit agnostic. 
        '''
        n_peaks = (len(parms)-1) // 4
        assert (n_peaks == self.n_peaks), f'\nGaussian function recieved parms with length which didnt make sense. Check your guess. aaaaaaa\n'

        voigt = np.zeros_like(freq_axis)
        for i in range(n_peaks):
            j = i*4
            #                              x,                 sigma,    gamma = 0.5*FWHM
            this_voigt = voigt_profile(freq_axis-parms[j+1],parms[j+2], 0.5*parms[j+3])
            this_voigt = parms[j+0]* (this_voigt/np.max(this_voigt))
            voigt = voigt + this_voigt
        noise_floor = parms[-1]
        voigt[ voigt < noise_floor ] = noise_floor

        return voigt
    
    def gauss_wrapper(self, parms, freq_axis, ind_peaks=False):
        ''' December 19, 2024
        gauss_wrapper(parms, freq_axis)
            Gaussian line shape

        Inputs:
        parms: List of length (n_peaks * 3) + 1
            The order of the vector is (Peak 0 Max, Peak 0 Center Loc, Peak 0 STD, ... , Noise Floor )
        freq_axis: ndarray containing the frequencies over which the peak should be plotted. Unit agnostic. 
        '''
        n_peaks = (len(parms)-1) // 3
        assert (n_peaks == self.n_peaks), f'\nGaussian function recieved parms with length which didnt make sense. Check your guess. aaaaaaa\n'

        peaks = np.zeros( (n_peaks, len(freq_axis)) )
        for i in range(n_peaks):
            j = i*3
            fwhm = parms[j+2]
            std = fwhm / (2*np.sqrt(2*np.log(2)))
            this_gauss = norm.pdf(freq_axis,loc=parms[j+1],scale=std)
            this_gauss = parms[j+0] * (this_gauss/np.max(this_gauss))
            peaks[i,:] = this_gauss
        noise_floor = parms[-1]
        
        if ind_peaks:
            return peaks
        else:
            gauss = np.sum(peaks, axis=0)
            gauss[ gauss < noise_floor ] = noise_floor
            return gauss
    
    def lorentz_wrapper(self, parms, freq_axis, ind_peaks=False):
        ''' December 19, 2024
        lorentz_wrapper(parms, freq_axis)
            Lorentzian line shape

        Inputs:
        parms: List of length (n_peaks * 3) + 1
            The order of the vector is (Peak 0 Max, Peak 0 Center Loc, Peak 0 FWHM, ... , Noise Floor )
        freq_axis: ndarray containing the frequencies over which the peak should be plotted. Unit agnostic. 
        '''
        n_peaks = (len(parms)-1) // 3
        assert (n_peaks == self.n_peaks), f'\nLorentzian function recieved parms with length which didnt make sense. Check your guess. aaaaaaa\n'
        
        peaks = np.zeros( (n_peaks, len(freq_axis)), dtype=complex )
        for i in range(n_peaks):
            j = i*3
            # this_lorentz = parms[j+2]/ ( 4*(freq_axis-parms[j+1])**2 + parms[j+2]**2)
            this_lorentz = 1 / (1j*(freq_axis-parms[j+1]) + parms[j+2]) 
            this_lorentz = this_lorentz / np.max(this_lorentz)
            peaks[i,:] = parms[j+0]*this_lorentz
        noise_floor = parms[-1]
    
        if ind_peaks:
            return np.abs( peaks )
        else:
            lorentz = np.abs( np.sum(peaks, axis=0) )
            lorentz[ lorentz < noise_floor ] = noise_floor
            return lorentz
    
    def printPopt(self, col_width=20):
        if self.peak_profile == 'gauss' or self.peak_profile == 'lorentz':
            for i in range(self.n_peaks):
                j = 3*i
                print(f'Peak {i} Parameters')
                print(f'  Amplit_{i:<{col_width}.0f}-----{self.popt[j]:>{col_width}.3f}')
                print(f'  Center_{i:<{col_width}.0f}-----{self.popt[j+1]:>{col_width}.3f}')
                print(f'  FWHM_{i:<{col_width}.0f}  -----{self.popt[j+2]:>{col_width}.3f}')
            print(f'---\n  Noise_{i:<{col_width}.0f} -----{self.popt[-1]:>{col_width}.3f}')
        else:
            for i in range(self.n_peaks):
                j = 4*i
                print(f'Peak {i} Parameters')
                print(f'  Amplit_{i:<{col_width}.0f}   -----{self.popt[j]:>{col_width}.3f}')
                print(f'  Center_{i:<{col_width}.0f}   -----{self.popt[j+1]:>{col_width}.3f}')
                print(f'  Norm_STD_{i:<{col_width}.0f} -----{self.popt[j+2]:>{col_width}.3f}')
                print(f'  Lor_FWHM_{i:<{col_width}.0f} -----{self.popt[j+3]:>{col_width}.3f}')
            print(f'---\n  Noise_{i:<{col_width}.0f}    -----{self.popt[-1]:>{col_width}.3f}')
        return


def fittingFunction(fitDict):

    #errorFunc = reduceInputs(findResidual, {'func':fitDict['func'], 'data':fitDict['data']})
    errorFunc = reduceInputs(findResidual, fitDict)
    rng = np.random.default_rng()

    guess = fitDict['guess']
    guess = guess * rng.random(np.shape(guess)) * 10 
    LB = fitDict['LB']
    UB = fitDict['UB']
   
    for i,val in enumerate(guess):
        if val < LB[i]:
            guess[i] = LB[i]
        if val > UB[i]:
            guess[i] = UB[i]

    singleFit = least_squares(
        fun = errorFunc,
        x0 = guess,
        bounds = (LB, UB),
        verbose = 0
    )

    popt = singleFit['x']
    error = np.linalg.norm(singleFit['fun'])

    if fitDict['verbose']==2:
        print('\tIteration complete.')

    return popt, error


def findResidual(parms, kwargs):
    func = kwargs['func']
    data = kwargs['data']
    testFit = func(parms)
    assert np.shape(testFit) == np.shape(data), f'\nData and function output have shapes {np.shape(data)} and {np.shape(testFit)}. That aint gonna work.\n'
    return np.abs(testFit-data).flatten()
    
    # print(np.shape(raw_resid))

    # # Gaussian filter to deprioritize the tails of the spectra
    # filter_length = len(raw_resid[0,:])
    # filter_x = np.arange(-filter_length/2, filter_length/2, 1)
    # gauss_filter = norm.pdf(filter_x, loc=0, scale=filter_length*0.33)
    # # gauss_filter = np.concatenate( [gauss_filter, gauss_filter], axis=0 )
    # resid = raw_resid * gauss_filter
    
    # print(np.shape(resid))
    # return resid.flatten()


def reduceInputs(bigFunc, kwargs):
    global reducedFunc
    def reducedFunc(x):
        val = bigFunc(x, kwargs)
        return val
    return reducedFunc