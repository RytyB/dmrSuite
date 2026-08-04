import numpy as np

def fwhm(spectrum, xaxis=None, write_all=False, integrate=True):
    ''' January 6, 2024
    fwhm(spectrum, xaxis=None, write_all=False)
        Find the FWHM of a single peak by finding points closest to zero-crossings
    
    Inputs:
        - spectrum         -- ndarray with single, real, symmetrical peak
        - xaxis            -- xaxis with same shape as spectrum. If given, FHWM is in units of xaxis
        - write_all        -- whether or not to return leftmost and rightmost crossings

    Outputs:
        - fwhm             -- Full Width Half Maximum of spectrum
        (OPT) left_cross   -- Index of spectrum for leftmost zero-crossing
        (OPT) right_cross  -- Index of spectrum for rightmost zero-crossing  
    '''

    spec = spectrum / np.max(spectrum)
    spec = spec - 0.5
    center_loc = np.argmax(spec)

    left_spec = spec[0:center_loc]
    right_spec = spec[center_loc:-1]

    left_cross = np.argmin( np.abs(left_spec) )
    right_cross = np.argmin( np.abs(right_spec) )
    right_cross = right_cross + center_loc
    fwhm = right_cross - left_cross

    if xaxis is not None:
        fwhm = xaxis[right_cross] - xaxis[left_cross]

    if write_all:
        return fwhm, left_cross, right_cross
    elif integrate:
        integral = np.sum( spec[left_cross:right_cross] )
        return integral
    else:
        return fwhm