"""Build the C++ simulation engine in place:   python setup.py build_ext --inplace"""
import sys

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

if sys.platform == "win32":
    compile_args, link_args = ["/O2", "/openmp", "/fp:precise"], []
else:
    compile_args, link_args = ["-O3", "-fopenmp"], ["-fopenmp"]

setup(
    name="powersim",
    ext_modules=[Pybind11Extension("src.engine._powersim", ["src/engine/powersim.cpp"],
                                   extra_compile_args=compile_args, extra_link_args=link_args, cxx_std=17)],
    cmdclass={"build_ext": build_ext},
)
