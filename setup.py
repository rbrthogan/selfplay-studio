"""Optional arithmetic acceleration for CPython, with an ordinary Python fallback."""

import os
import platform
import sys
import sysconfig

from setuptools import Extension, setup

extensions = []
if (
    sys.implementation.name == "cpython"
    and not sysconfig.get_config_var("Py_GIL_DISABLED")
    and os.environ.get("SELFPLAY_NO_NATIVE") != "1"
):
    extensions.extend(
        Extension(
            f"selfplay.{module}",
            sources=[f"src/selfplay/{module.replace('.', '/')}.c"],
            optional=True,
            # Keep each arithmetic operation rounded in the same order as Python.
            extra_compile_args=["/fp:strict"] if os.name == "nt" else ["-O3", "-ffp-contract=off"],
            define_macros=[("Py_LIMITED_API", "0x030A0000")],
            py_limited_api=True,
        )
        for module in ("search._puct", "evaluation._connect4")
    )
    if (
        sys.platform == "darwin"
        and platform.machine() == "arm64"
        and os.environ.get("SELFPLAY_NO_METAL") != "1"
    ):
        extensions.append(
            Extension(
                "selfplay.search._metal",
                sources=["src/selfplay/search/_metal.m"],
                optional=True,
                define_macros=[("Py_LIMITED_API", "0x030A0000")],
                py_limited_api=True,
                extra_compile_args=["-fobjc-arc", "-fobjc-arc-exceptions"],
                extra_link_args=[
                    "-framework",
                    "Foundation",
                    "-framework",
                    "Metal",
                    "-framework",
                    "MetalPerformanceShaders",
                    "-framework",
                    "MetalPerformanceShadersGraph",
                ],
            )
        )
setup(ext_modules=extensions)
