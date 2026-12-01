"""Prospective noise-scale comparison using the graph's conserved mode."""
import sys
from pathlib import Path
from threadpoolctl import threadpool_limits
from confirmation import main

if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    with threadpool_limits(limits=1):
        for adaptive in (False, True):
            main(root, seeds=range(6120201,6120209), estimate_noise=adaptive,
                 result_name='noise_'+('estimated' if adaptive else 'nominal')+'.json')
