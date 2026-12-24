from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

setup(
    ext_modules=[
        Pybind11Extension(
            "codesearch._hnsw",
            ["src/cpp/bindings.cpp", "src/cpp/hnsw.cpp"],
            depends=["src/cpp/hnsw.hpp"],
            cxx_std=17,
            extra_compile_args=["-O3"],
        )
    ],
    cmdclass={"build_ext": build_ext},
)
