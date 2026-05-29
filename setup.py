from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="thesis-network-agent",
    version="0.1.0",
    author="zodamlja-max",
    description="AI agent for intelligent wireless network selection",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/zodamlja-max/Thesis",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "License :: OSI Approved :: MIT License",
    ],
    python_requires=">=3.9",
    install_requires=requirements,
)
