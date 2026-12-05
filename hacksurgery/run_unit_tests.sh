cd /outputs/halo-private
PYTHONPATH=/outputs/halo-private python -m pytest hacksurgery/test_deletion_mask.py -q -x -p no:cacheprovider 2>&1 | tail -40
