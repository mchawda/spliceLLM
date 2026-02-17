"""SpliceLLM — out-of-core inference engine for large language models."""

from setuptools import setup, find_packages

setup(
    name="splicellm",
    version="0.2.0",
    description="Out-of-core inference engine — run LLMs of any size by streaming layers from disk",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    author="NIA Pte Ltd",
    license="Apache-2.0",
    python_requires=">=3.10",
    packages=find_packages(),
    install_requires=[
        "torch>=2.1",
        "transformers>=4.36",
        "safetensors>=0.4",
        "accelerate>=0.25",
        "psutil>=5.9",
    ],
    extras_require={
        "compression": ["bitsandbytes>=0.41"],
        "download": ["huggingface-hub>=0.19"],
        "lora": ["peft>=0.7"],
        "all": [
            "bitsandbytes>=0.41",
            "huggingface-hub>=0.19",
            "peft>=0.7",
        ],
        "dev": ["pytest", "pytest-asyncio"],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
