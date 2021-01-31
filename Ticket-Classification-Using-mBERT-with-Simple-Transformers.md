# Technical Background

**BERT** is a language representation model from Google AI. It uses a multi-layer bidirectional Transformer encoder.

**mBERT** is a multi-lingual version of Bidirectional Encoder Representations from Transformers (BERT). 

## Thai language models from HuggingFace

* Thai language models are available from HuggingFace.

# Colab Notebook

## Environmental Setup

* Mount Google Drive

`from google.colab import drive`

`drive.mount('/content/gdrive')`

* change directory to where the dataset is stored.

`import os`

`os.chdir('/content/gdrive/My Drive/Colab Notebooks/mylanguage-models/')`

`os.getcwd()`

* Change runtime type in Google Colab notebook to GPU

`Runtime -> Change runtime type --> GPU`

* Check GPU utilization for Nvidia board using Nvidia System Management Interface (nvidia-smi)

`!nvidia-smi`

* Check whether torch is available -- The output should be **True**.

`import torch`

`torch.cuda.is_available()`

* Install transformers

`!pip -q install transformers`

* Install simple transformers

`!pip -q install simpletransformers`

* Install pythainlp

`!pip -q install pythainlp[full]`


## Data preparation

* import basic packages

`import numpy as np`

`import pandas as pd`

`import matplotlib.pyplot as plt`

`%matplotlib inline`

* Read the ticket dataset from a file. We will use the simplest pre-processed data set with only custom name removal.

`df = pd.read_csv('dataset/helpdesk-tickets/ticket-preprocessing+name-cleansing-31Jan2021.csv')`

`df.head()`






# References

## Research articles:
* Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova, "_**BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding**_," (https://arxiv.org/abs/1810.04805)

## Blogs:
* MultilingualToxicComment(mBERT,XLM-R,transformers) at https://www.kaggle.com/falsedmitry/multilingualtoxiccomment-mbert-xlm-r-transformers)