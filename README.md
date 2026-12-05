# SiRax — Synthetic Visual Reasoning & Analysis

**SiRax** is a synthetic visual reasoning and analysis project that evaluates how vision-language models understand and answer questions about generated images.

## Project Overview

SiRax creates synthetic images, prepares question-answer datasets, tests vision-language models, and evaluates their responses against ground-truth answers.

## Key Features

- **Synthetic Image Generation:** Generates images containing geometric shapes and different colours.
- **Dataset Creation:** Stores images, questions, and ground-truth answers.
- **Model Testing:** Tests vision-language models, including Qwen3-VL and Moondream.
- **Automated Evaluation:** Compares model predictions with ground-truth answers.
- **Performance Analysis:** Calculates accuracy and analyses model capabilities.
- **Interactive Dashboard:** Uses Streamlit to display evaluation results and visualisations.

## Project Pipeline

1. Generate synthetic images.
2. Create questions and ground-truth answers.
3. Prepare the dataset.
4. Test vision-language models.
5. Store model predictions.
6. Evaluate model responses.
7. Analyse performance.
8. Display results through the Streamlit dashboard.

## Technology Stack

- Python
- Streamlit
- Pandas
- Matplotlib
- Pillow
- Qwen3-VL
- Moondream
- Ollama

## Project Structure

```text
SiRax/
├── Images/
│   └── generated/
├── dataset/
├── evaluation/
├── metadata/
├── model_testing/
├── prompts/
├── results/
├── src/
├── app.py
├── requirements.txt
└── README.md
```

## Running the Dashboard

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## Objective

The objective of SiRax is to build a repeatable framework for generating synthetic visual reasoning tasks and analysing the performance of vision-language models.

---

**Project:** SiRax  
**Track:** Visual Task Factory  
**Focus:** Synthetic Data Generation and Vision-Language Model Evaluation