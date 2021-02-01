# Introduction

**Simple Transformers** is a Python library that acts as a wrapper for **Transformers** library by [Transformers by HuggingFace](https://huggingface.co/transformers/). It facilitates the use of pre-trained Transformers models for various tasks such as text classification.

To use Simple Transformers for text classification, perform the following steps.

1. Install transformers and simpletransformers

`!pip install --quiet transformers`

`!pip install --quiet simpletransformers` 

2. Obtain a dataset and put into a pandas dataframe. It is recommended that the dataframe should contain two columns: **text** column and **labels** column.

`import pandas as pd`

`df = pd.read_csv('dataset-file.csv')`

`df.columns = ['text', 'labels']`




# References:

## Research articles

* something

## Blogs

* Simple Transformers — Introducing The Easiest Way To Use BERT, RoBERTa, XLNet, and XLM (https://towardsdatascience.com/simple-transformers-introducing-the-easiest-bert-roberta-xlnet-and-xlm-library-58bf8c59b2a3)
* Simple Transformers on Github (https://github.com/ThilinaRajapakse/simpletransformers)