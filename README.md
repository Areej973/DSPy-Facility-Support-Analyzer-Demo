# DSPy Facility Support Analyzer Demo

An automated pipeline built with DSPy to analyze facility support messages. The system processes incoming text requests to determine their urgency level, sentiment, and relevant categories using advanced language models and automated prompt optimization.

## Table of Contents
- [Features](#features)
- [Installation](#installation)
- [Setup and Configuration](#setup-and-configuration)
- [Dataset Preparation](#dataset-preparation)
- [Model Architecture](#model-architecture)
- [Evaluation and Metrics](#evaluation-and-metrics)
- [Optimization (GEPA)](#optimization-gepa)

---

## Features
- **Multi-task Classification**: Simultaneously extracts urgency, sentiment, and multiple facility categories from a single text message.
- **Chain-of-Thought (CoT)**: Enforces step-by-step reasoning for each extraction module to ensure higher accuracy.
- **Automated Prompt Optimization**: Uses the Generation and Evaluation of Prompt Agents (GEPA) optimizer to refine system instructions based on textual feedback.
- **Asynchronous Evaluation**: High-throughput validation utilizing multi-threading for parallel language model API requests.

---

## Installation

Ensure you have Python installed, then install the required dependencies:

pip install dspy-ai requests

Setup and Configuration

The system requires an OpenAI API key. In a Google Colab environment, secure your key using the User Data secrets manager.
Python

import dspy
from google.colab import userdata

# Retrieve API key securely
api_key = userdata.get("OPENAI_API_KEY")

# Initialize the primary Language Model
lm = dspy.LM("openai/gpt-4.1-nano", temperature=1, api_key=api_key)
dspy.configure(lm=lm)

## Dataset Preparation

The dataset is fetched dynamically from a remote JSON repository. The data is wrapped into dspy.Example objects, shuffled with a fixed random seed for reproducibility, and split into training, validation, and test sets.
Python

import requests
import json
import random

def init_dataset():
    url = "[https://raw.githubusercontent.com/meta-llama/llama-prompt-ops/refs/heads/main/use-cases/facility-support-analyzer/dataset.json](https://raw.githubusercontent.com/meta-llama/llama-prompt-ops/refs/heads/main/use-cases/facility-support-analyzer/dataset.json)"
    dataset = json.loads(requests.get(url).text)
    
    dspy_dataset = [
        dspy.Example({
            "message": d['fields']['input'],
            "answer": d['answer'],
        }).with_inputs("message")
        for d in dataset
    ]
    
    random.Random(0).shuffle(dspy_dataset)
    
    train_set = dspy_dataset[:int(len(dspy_dataset) * 0.33)]
    val_set = dspy_dataset[int(len(dspy_dataset) * 0.33):int(len(dspy_dataset) * 0.66)]
    test_set = dspy_dataset[int(len(dspy_dataset) * 0.66):]

    return train_set, val_set, test_set

train_set, val_set, test_set = init_dataset()

## Model Architecture

The program defines structural DSPy Signatures mapping input text to structured, strictly bound outputs. These signatures are orchestrated inside a dspy.Module via dspy.ChainOfThought predictors.
Python

from typing import List, Literal

class FacilitySupportAnalyzerUrgency(dspy.Signature):
    """Read the provided message and determine the urgency."""
    message: str = dspy.InputField()
    urgency: Literal['low', 'medium', 'high'] = dspy.OutputField()

class FacilitySupportAnalyzerSentiment(dspy.Signature):
    """Read the provided message and determine the sentiment."""
    message: str = dspy.InputField()
    sentiment: Literal['positive', 'neutral', 'negative'] = dspy.OutputField()

class FacilitySupportAnalyzerCategories(dspy.Signature):
    """Read the provided message and determine the set of categories applicable to the message."""
    message: str = dspy.InputField()
    categories: List[Literal[
        "emergency_repair_services", "routine_maintenance_requests", 
        "quality_and_safety_concerns", "specialized_cleaning_services", 
        "general_inquiries", "sustainability_and_environmental_practices", 
        "training_and_support_requests", "cleaning_services_scheduling", 
        "customer_feedback_and_complaints", "facility_management_issues"
    ]] = dspy.OutputField()

class FacilitySupportAnalyzerMM(dspy.Module):
    def __init__(self):
        self.urgency_module = dspy.ChainOfThought(FacilitySupportAnalyzerUrgency)
        self.sentiment_module = dspy.ChainOfThought(FacilitySupportAnalyzerSentiment)
        self.categories_module = dspy.ChainOfThought(FacilitySupportAnalyzerCategories)

    def forward(self, message: str):
        urgency = self.urgency_module(message=message)
        sentiment = self.sentiment_module(message=message)
        categories = self.categories_module(message=message)

        return dspy.Prediction(
            urgency=urgency.urgency,
            sentiment=sentiment.sentiment,
            categories=categories.categories
        )

program = FacilitySupportAnalyzerMM()

## Evaluation and Metrics

The evaluation setup relies on a comprehensive metric function that calculates exact matches for categorical labels and handles multi-label correctness for categories. It generates detailed text feedback alongside numerical scores.
Python

# Evaluation execution
evaluate = dspy.Evaluate(
    devset=test_set,
    metric=metric_with_feedback,
    num_threads=32,
    display_table=True,
    display_progress=True
)

evaluate(program)

## Optimization (GEPA)

The program uses Generation and Evaluation of Prompt Agents (GEPA) to automatically optimize instructions. GEPA leverages a highly capable critique model (e.g., gpt-5 reflection model) to analyze the produced textual feedback and rewrite the internal prompts for enhanced accuracy.
Python

from dspy import GEPA

optimizer = GEPA(
    metric=metric_with_feedback,
    auto="light", 
    num_threads=32,
    track_stats=True,
    use_merge=False,
    reflection_lm=dspy.LM(model="gpt-5", temperature=1.0, max_tokens=32000, api_key=api_key)
)

# Compiling the program optimizes the prompts based on the training dataset
optimized_program = optimizer.compile(program, trainset=train_set)

## Inspecting Optimized Prompts

To view the engineered prompts generated by the optimizer for each predictor module, run the following loop:
Python

for name, pred in optimized_program.named_predictors():
    print("================================")
    print(f"Predictor: {name}")
    print("================================")
    print("Prompt:")
    print(pred.signature.instructions)
    print("*********************************")
