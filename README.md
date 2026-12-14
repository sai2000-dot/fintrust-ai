# FinTrust AI

An evaluation-driven financial question-answering system focused on numerical reasoning, evidence-grounded retrieval, and trustworthy AI.

**Project status:** Under development

## Problem Statement

Large language models can generate incorrect numerical calculations and unsupported answers when reasoning over financial documents.

FinTrust aims to address these limitations by combining information retrieval, deterministic calculation tools, and evidence validation.

## Research Question

Can evidence-grounded retrieval, deterministic calculation tools, and answer validation improve the numerical accuracy and reliability of LLM-based financial question answering?

## Research Foundation

- Paper: [FinQA: A Dataset of Numerical Reasoning over Financial Data](https://aclanthology.org/2021.emnlp-main.300/)
- Primary dataset: [FinQA](https://github.com/czyssrs/FinQA)
- Secondary dataset: [ConvFinQA](https://github.com/czyssrs/ConvFinQA)

## Project Objectives

- Build a reproducible data processing pipeline.
- Establish traditional machine learning baselines.
- Develop a retrieval-augmented generation system.
- Implement tool-assisted numerical reasoning.
- Evaluate accuracy, reliability, latency, and cost.
- Implement evidence validation and abstention mechanisms.
- Develop a containerized, monitored AI application.

## Technology Stack

Currently configured:

- Python 3.12
- uv
- Git

Additional technologies will be introduced throughout development.

## Getting Started

Requirements:

- Python 3.12
- uv
- Git

Install the project environment:

```bash
uv sync --locked
```

Run the application:

```bash
uv run fintrust-ai
```

## Research Methodology

The planned experiments will compare:

1. Traditional retrieval and rule-based baseline.
2. Standalone large language model.
3. LLM with retrieval-augmented generation.
4. LLM with retrieval and calculation tools.
5. LLM with retrieval, calculation tools, and evidence validation.

Experimental results will be documented after implementation and evaluation.

## Author

Saivenkat Sangepu

## Acknowledgments

This project is inspired by the FinQA research paper and its associated dataset.