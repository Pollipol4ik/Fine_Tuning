"""
Утилиты для подавления предупреждений.
"""

import warnings
import urllib3
import os


def suppress_warnings():
    """Подавляет различные предупреждения для чистого вывода"""
    # Подавляем предупреждения Python
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message=".*pin_memory.*")
    warnings.filterwarnings("ignore", message=".*CUDA is not available.*")
    warnings.filterwarnings("ignore", message=".*deprecated.*")
    
    # Подавляем предупреждения urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    
    # Настраиваем PyTorch для подавления предупреждений
    os.environ['PYTHONWARNINGS'] = 'ignore'











