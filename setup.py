from setuptools import setup, find_packages

setup(
    name="CMTSSL",
    version="0.1",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "matplotlib",
        "numpy",
        "pandas",
        "rasterio",
        "scikit-learn",
        "scipy",
        "timm",
        "thop",
        "yaml",
    ],
)
