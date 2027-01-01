# Adult Census Income EDA project

## Overview

The main objective of this project is to perform exploratory data analysis (EDA) on the Adult Census Income dataset.

The goal is to understand the characteristics of the dataset, and evaluate its suitability for machine learning.

A secondary objective is to find how each feature is associated with income.

## Objectives

- Understand how the dataset is structured
- Identify data quality issues (i.e. missing values)
- Explore how features are distributed in the dataset
- Investigate how the features and income are related.
- Visualize statistical patterns. 

## Dataset

- Source: UCI Machine Learning Repository
- Dataset: Adult Census Income
- Samples: 48842
- Features: 14
- URL: https://archive.ics.uci.edu/dataset/2/adult

## Installation

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

## Project Structure

- `src/`: Reusable data analysis modules.
- `learning/`: Learning exercises and programming notes.
- `reports/`: Data analysis reports.
- `figures/`: Visualizations.

## Development Environment

- Python 3.14.4
- WSL2 (Ubuntu)
- Visual Studio Code