"""
Configuration parser for DeepSORT
"""

import yaml
from pathlib import Path


class EasyDict(dict):
    """Dictionary that allows access via dot notation"""
    def __init__(self, d=None):
        if d is not None:
            for k, v in d.items():
                setattr(self, k, EasyDict(v) if isinstance(v, dict) else v)
    
    def __setattr__(self, name, value):
        if isinstance(value, dict):
            value = EasyDict(value)
        super(EasyDict, self).__setattr__(name, value)
        super(EasyDict, self).__setitem__(name, value)
    
    __setitem__ = __setattr__


def get_config():
    """Get default configuration"""
    config = EasyDict()
    
    config.DEEPSORT = EasyDict()
    config.DEEPSORT.REID_CKPT = "deep_sort_pytorch/deep_sort/deep/checkpoint/ckpt.t7"
    config.DEEPSORT.MAX_DIST = 0.2
    config.DEEPSORT.MIN_CONFIDENCE = 0.3
    config.DEEPSORT.MAX_IOU_DISTANCE = 0.7
    config.DEEPSORT.MAX_AGE = 70
    config.DEEPSORT.N_INIT = 3
    config.DEEPSORT.NN_BUDGET = 100
    
    # Add merge_from_file method
    def merge_from_file(config_file):
        try:
            if Path(config_file).exists():
                with open(config_file, 'r') as f:
                    yaml_config = yaml.safe_load(f)
                
                if yaml_config and 'DEEPSORT' in yaml_config:
                    for key, value in yaml_config['DEEPSORT'].items():
                        if hasattr(config.DEEPSORT, key):
                            setattr(config.DEEPSORT, key, value)
        except Exception as e:
            print(f"Warning: Could not load config from {config_file}: {e}")
    
    config.merge_from_file = merge_from_file
    
    return config
