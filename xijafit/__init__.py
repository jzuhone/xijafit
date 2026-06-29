from .fit import XijaFit, XijaParamGui
from .dashboard import run_model, make_dashboard, find_anomaly_ind

__version__ = '1.0'

def test(*args, **kwargs):
    '''
    Run py.test unit tests.
    '''
    import testr
    return testr.test(*args, **kwargs)
