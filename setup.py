from pathlib import Path
import sys

from setuptools import setup

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "python"))

from _jabr_build import make_cmdclasses

setup(cmdclass=make_cmdclasses(HERE))
