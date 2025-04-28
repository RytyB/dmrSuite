import os
import re
import numpy as np


def is_float(my_val):
    '''
    Stupid function that should already exist in python. (I'm angry I have to write this.)

    Checks to see if string can be made float. Returns boolean. 
    '''
    try:
        float(my_val)
        return True
    except ValueError:
        return False 


class brukerHeader:
    ''' December 12, 2024
    Creates a brukerHeader object from a string path to Bruker header file.
    
    Methods
    -------
    __init__(string_path):
        returns brukerHeader object
    pprint(alpha=True):
        prints tabulated attributes to console, returns None
            - if alpha=True, attributes are alphabetized before printing

    Attributes
    ----------
    Attributes are the data entries of the header file.
    
    Adapted from previous authors:
    ??/200?, Dustin Ragan -- MATLAB
    06/2019, Keith Michel -- MATLAB
    04/2024, Ryan Boyce   -- Python
    '''

    def __init__(self, path_to_header:str):
    
        assert os.path.isfile(path_to_header), f'\nHeader file {path_to_header} not found. Do better.\n'

        # Open file
        with open(path_to_header, 'r') as f:
            rawtext = f.read()

        # Remove lines starting in $$
        rawtext = re.sub(r'\n\${2}[^\n]+', ' ', rawtext)
        
        # Find parameter names and corresponding values
        params = re.findall(r'\#{2}\$*(\w+)=(.*?)(?=\n\#{2})', rawtext, re.DOTALL)

        for param in params:
            key = param[0]
            value = param[1].strip()

            if '\n' not in value:
                # Numeric or string value
                try:
                    value = float(value)
                    if value.is_integer():
                        value = int(value)
                except ValueError:
                    pass
            else:
                # Handle multi-line values
                shape_match = re.match(r'^\(([\d, ]+)\)', value)
                if shape_match:
                    shape = list(map(int, shape_match.group(1).split(',')))
                    value = re.sub(r'\n', ' ', value)
                    value = re.search(r'\) (.*)$', value).group(1)
                    if not re.search(r'\d', value):
                        value = re.findall(r'(\S+)', value)
                        if len(value) == 1:
                            value = value[0]
                    else:
                        test_for_strings = value.split(' ')
                        # If all elements are numeric
                        if all( [is_float(ele) for ele in test_for_strings] ):
                            value = np.fromstring(value, sep=' ')
                            if len(shape) > 1:
                                value = np.reshape(value, shape)
                        # If there's a mixture of datatypes
                        else:
                            value = test_for_strings
                        

            # Process lists with multiple datatypes such as ExcPulse1
            if type(value)==str:
                if ',' in value:
                    value = value.split(',')
                    value = [s.strip('() ') for s in value]

            # Cleanup
            if isinstance(value, str):
                value = value.rstrip()
                value = re.sub(r'^<(.*)>$', r'\1', value)


            setattr(self, key, value)
        return

    def pprint(self, alpha=True):
        '''
        pprint(alpha=True):
        prints tabulated attributes to console, returns None
            - if alpha=True, attributes are alphabetized before printing
        '''
        as_dict = self.__dict__
        keys = list(as_dict.keys())

        if alpha:
            keys.sort()

        non_list_types = [str, float, int]
        for key in keys:
            line = as_dict[key]
            if len(np.shape(line)) > 1:
                line = line.flatten()
            match np.size(line):
                case 0:
                    val = 'None'
                case 1:
                    if type(line) in non_list_types:
                        val = line
                    else:
                        val = f'{line[0]}'
                case 2:
                    val = f'[{line[0]}, {line[1]}]'
                case 3:
                    val = f'[{line[0]}, {line[1]}, {line[2]}]'
                case _:
                    val = f'[{line[0]}, {line[1]}, {line[2]}, ...]'

            print(f'{key:<{30}}-----{val:>{50}}')
        return
    
