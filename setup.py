from pathlib import Path

from setuptools import find_packages, setup


README = Path("README.md").read_text(encoding="utf-8", errors="ignore")


setup(
    name="research-llm",
    version="0.1.0",
    description="Domain-specific research analytics pipeline using transfer learning, PEFT, RLHF, and quantization.",
    long_description=README,
    long_description_content_type="text/markdown",
    python_requires=">=3.11",
    packages=find_packages(include=["data", "evaluation", "models", "notebooks", "scripts", "techniques"]),
    py_modules=[
        "analysis",
        "app",
        "config",
        "elmo_embedder",
        "main",
        "peft_comparison",
        "prompts",
        "rlhf",
        "run_rlhf",
    ],
    include_package_data=True,
)
