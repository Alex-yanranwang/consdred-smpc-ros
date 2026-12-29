from setuptools import setup, find_packages

setup(
    name="consdred_smpc_ros",
    version="0.2.0",
    packages=find_packages("src"),
    package_dir={"": "src"},
)
