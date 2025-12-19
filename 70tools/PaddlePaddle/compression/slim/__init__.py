

from __future__ import absolute_import
from ..slim import models
from ..slim import prune
# from ..slim import nas
from ..slim import analysis
# from ..slim import dist
# from ..slim import quant
from ..slim import dygraph
# from ..slim import auto_compression
__all__ = [
    'models', 'prune', 'nas', 'analysis', 'dist', 'quant', 'dygraph',
    'auto_compression'
]

from ..slim.dygraph import *
__all__ += dygraph.__all__
from ..slim.analysis import *
__all__ += analysis.__all__
