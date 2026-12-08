#!/usr/bin/env python3
"""Run from a source checkout without installation; paths are explicit."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from avito_ctr.__main__ import main
if __name__=='__main__':main()
