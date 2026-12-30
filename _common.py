"""Shared paths and model specifications for the GenAI acceptance analysis."""
import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data', 'genai_acceptance_400.csv')
OUT = os.path.join(ROOT, 'output')
os.makedirs(OUT, exist_ok=True)

CONSTRUCTS = ['PEOU', 'PU', 'IQC', 'LCC', 'PR']
OBS = ([f'{c}{i}' for c in CONSTRUCTS for i in range(1, 5)] + ['USE_FRE_n', 'USE_DUR_n'])

FRE_MAP = {'Once every few months': 1, '1-2 times a month': 2,
           '2-3 times a week': 3, 'Daily': 4}
DUR_MAP = {'Less than 30 minutes': 1, '30 minutes - 1 hour': 2, 'More than 1 hour': 3}

PLATFORMS = ['ChatGPT', 'Claude', 'Dall-E', 'Deepseek', 'Google Gemini', 'Manus',
             'Microsoft Copilot', 'Midjourney', 'NotebookLM', 'Perplexity',
             'Not Using All AI Platforms']
PURPOSES = ['Work', 'Education', 'Entertainment', 'Translation']

MEASUREMENT = """
PEOU =~ PEOU1 + PEOU2 + PEOU3 + PEOU4
PU =~ PU1 + PU2 + PU3 + PU4
IQC =~ IQC1 + IQC2 + IQC3 + IQC4
LCC =~ LCC1 + LCC2 + LCC3 + LCC4
PR =~ PR1 + PR2 + PR3 + PR4
USE =~ USE_FRE_n + USE_DUR_n
"""
STRUCTURAL = """
PU ~ PEOU + IQC + LCC + PR
USE ~ PEOU + PU + IQC + LCC
PEOU ~ PR
IQC ~ PR
LCC ~ PR + IQC
"""
LATENT = {'PEOU', 'PU', 'IQC', 'LCC', 'PR', 'USE'}


def load_clean():
    """Read the published CSV and derive the analysis variables."""
    return pd.read_csv(os.path.join(OUT, 'clean.csv'))
