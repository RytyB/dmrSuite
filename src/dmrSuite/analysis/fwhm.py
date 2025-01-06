import numpy as np

def fwhm(spectrum, xaxis=None, write_all=False):
    ''' January 6th, 2024
    
    WRITE ME!!!
    assuming a symmetrical peak
    
    '''

    spec = spectrum / np.max(spectrum)
    spec = spec - 0.5
    center_loc = np.argmax(spec)

    left_spec = spec[0:center_loc]
    right_spec = spec[center_loc:-1]

    left_cross = np.argmin( np.abs(left_spec) ) + 1
    right_cross = np.argmin( np.abs(right_spec) ) - 1
    right_cross = right_cross + center_loc
    fwhm = right_cross - left_cross

    if xaxis is not None:
        fwhm = xaxis[right_cross] - xaxis[left_cross]

    if write_all:
        return fwhm, left_cross, right_cross
    else:
        return fwhm