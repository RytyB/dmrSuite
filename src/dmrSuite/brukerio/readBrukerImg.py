import numpy as np
import os

from . import brukerHeader

def readBrukerImg(path_to_scan=None, reco_number=1):
    ''' December 12, 2024
    readBrukerImg(path_to_scan, reco_number=1, show_imgs=False)
        Reads a reconstructed image from ParaVision into a numpy ndarray.
    
    Inputs:
        - path_to_scan    -- string with path to scan directory
        - reco_number     -- which reconstruction to populate
 
    Outputs:
        - image matrix    -- ndarray with shape (N_Slices, SpecMatrix[0], SpecMatrix[1])

    Adapted from previous authors:
    ??/200?, Dustin Ragan
    06/2019, Keith Michel
    04/2024, Ryan Boyce
    '''
    
    full_dir = os.path.join(path_to_scan, 'pdata', str(reco_number))
    reco = brukerHeader(os.path.join(full_dir, 'reco'))

    with open(os.path.join(full_dir, '2dseq'), 'rb') as f:
        if reco.RECO_wordtype == '_16BIT_SGN_INT':
            data = np.fromfile(f, dtype=np.int16)
        elif reco.RECO_wordtype == '_32BIT_SGN_INT':
            data = np.fromfile(f, dtype=np.int32)
        else:
            raise ValueError('Unrecognized image data type')

    img_size = reco.RECO_size.astype(np.int64)

    if len(img_size) > 1:
        img_size = img_size[:2]
        n_xy = max(img_size)
        n_z = len(data) // np.prod(img_size)
        data = np.reshape(data, (n_z, n_xy, n_xy))
        return np.squeeze(data)

    else:
        print('\nReconstruction data is 1D. Further analysis is required.\n')
        return np.squeeze(data)