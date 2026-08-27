"""Installation script for the 'ext_template' python package."""

import os
try:
    import toml
except Exception:
    try:
        import tomllib as toml
    except Exception:
        try:
            import pip._vendor.tomli as toml
        except Exception:
            toml = None

from setuptools import setup

EXTENSION_PATH = os.path.dirname(os.path.realpath(__file__))
toml_path = os.path.join(EXTENSION_PATH, "config", "extension.toml")
if toml is not None and os.path.exists(toml_path):
    with open(toml_path, "r", encoding="utf-8") as f:
        EXTENSION_TOML_DATA = toml.loads(f.read()) if hasattr(toml, 'loads') else toml.load(toml_path)
else:
    EXTENSION_TOML_DATA = {
        "package": {
            "author": "LimX Dynamics",
            "maintainer": "LimX Dynamics",
            "repository": "",
            "version": "0.1.0",
            "description": "LimX RL Forge",
            "keywords": ["robotics", "rl"]
        }
    }

# Minimum dependencies required prior to installation
INSTALL_REQUIRES = [
    # NOTE: Add dependencies
    "psutil",
]

# Installation operation
setup(
    name="humanoid-rl-isaaclab",
    packages=["limx_rl_forge"],
    author=EXTENSION_TOML_DATA["package"]["author"],
    maintainer=EXTENSION_TOML_DATA["package"]["maintainer"],
    url=EXTENSION_TOML_DATA["package"]["repository"],
    version=EXTENSION_TOML_DATA["package"]["version"],
    description=EXTENSION_TOML_DATA["package"]["description"],
    keywords=EXTENSION_TOML_DATA["package"]["keywords"],
    install_requires=INSTALL_REQUIRES,
    license="Apache 2.0",
    include_package_data=True,
    python_requires=">=3.10",
    classifiers=[
        "Natural Language :: English",
        "Programming Language :: Python :: 3.10",
        "Isaac Sim :: 4.5.0",
    ],
    zip_safe=False,
)
