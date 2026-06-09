from setuptools import setup, find_packages

setup(
    name="skincare-rag-system",
    version="1.0.0",
    description="Retrieval-Augmented Generation system for skincare product recommendations",
    author="Piyali Narnaware",
    packages=find_packages(),
    install_requires=[
        "pandas>=2.0.0",
        "numpy>=1.25.0",
        "nltk>=3.8.0",
        "transformers>=4.41.0",
        "sentence-transformers>=3.0.0",
        "chromadb>=0.5.0",
        "scikit-learn>=1.2.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.13.0",
    ],
    python_requires=">=3.10",
)
