import numpy as np
import time
from scipy.optimize import least_squares
from multiprocessing import Pool


class fidFit:
    ''' December 12, 2024

    Attributes
    ----------

    
    Methods
    -------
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
          
        # Parallelization. Each fit algorithm can happen on its own core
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
            print(f'Fitting success after {elapsed_time/60} min.')
        return

    def fidFunc(self, parms, taxis):
        '''
        Inputs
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

    Methods
    -------
    '''
    def __init__(self, taxis, data, n_peaks=1, n_fits=1, n_proc=1, peak_profile='gauss', guess=None, LB=None, UB=None, verbose=0):
        
        # Initialize dictionary object to hold fitting parameters
        fitDict = {}
        fitDict['data'] = data
        fitDict['verbose'] = verbose

        if peak_profile == 'gauss':
            fitDict['func'] = reduceInputs(self.gauss_wrapper, taxis)
        elif peak_profile == 'lorentz':
            fitDict['func'] = reduceInputs(self.lorentz_wrapper, taxis)
        elif peak_profile == 'voigt':
            fitDict['func'] = reduceInputs(self.voigt_wrapper, taxis)
        else:
            raise Exception(f'\npeak_profile must be either \"gauss\", \"lorentz\", or \"voigt\". \"{peak_profile}\" was given.\n')

        

        return
    
    def voigt_wrapper(self):
        print('\nVoigt doesnt exist yet dummy\n')
        return
    
    def gauss_wrapper(self):
        print('\nGaussian doesnt exist yet dummy\n')
        return
    
    def lorentz_wrapper(self):
        print('\nLorentzian doesnt exist yet dummy\n')
        return 
    
    def printPopt(self, col_width=20):
        print('\nPretty print not implemented yet dummy\n')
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
    return np.abs(testFit - data).flatten()


def reduceInputs(bigFunc, kwargs):
    global reducedFunc
    def reducedFunc(x):
        val = bigFunc(x, kwargs)
        return val
    return reducedFunc