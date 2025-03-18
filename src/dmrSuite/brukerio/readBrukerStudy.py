import os
from . import brukerHeader

def readBrukerStudy(data_dir:str, printing=False):
    ''' March 18, 2025
    readBrukerStudy(data_dir:str)
        Prints the contents of a Bruker data directory to console for preview

    Inputs:
        - data_dir  -- string with path to data directory
    Outputs:
        - None

    Adapted from previous authors:
    09/2017, Chris Walker
    06/2019, Keith Michel
    03/2025, Ryan Boyce
    '''    

    assert os.path.isdir( data_dir ), 'Please enter a valid Bruker data directory'

    scans = []
    with os.scandir( data_dir ) as sub_folders:
        for folder in sub_folders:
            if folder.is_dir() and folder.name.isnumeric():
              scans.append( int(folder.name) ) 
    
    scans.sort()

    subj = brukerHeader( os.path.join(data_dir, 'subject') )
    study_name = subj.SUBJECT_study_name[0].strip('<\'()>)}')
    msg = f'Study: {study_name}\n'
    msg = msg + '------------------------------------\n'

    for scan in scans:
        scan_dir = os.path.join(data_dir, f'{scan:.0f}')
        if os.path.isfile( os.path.join(scan_dir, 'method') ):
            
            acqp = brukerHeader( os.path.join(scan_dir, 'acqp') )
            method = brukerHeader( os.path.join(scan_dir, 'method') )
            
            scan_name = ' '.join( [ele.strip('<') for ele in acqp.ACQ_scan_name[0:-1]]) #<-- Behold the most disgusting line of python I've ever written
            nuc = method.PVM_Nucleus1[0].strip("\'")
            
            msg = msg + f'Scan #{scan:.0f}: {scan_name} -- {method.Method}-{nuc}\n'
        
        else:
            msg = msg + f'Scan #{scan:.0f}: no method header found\n'
    
    if printing:
        print(msg)

    return msg