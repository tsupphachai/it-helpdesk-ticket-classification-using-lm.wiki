# Introduction

**Simple Transformers** is a Python library that acts as a wrapper for **Transformers** library by [Transformers by HuggingFace](https://huggingface.co/transformers/). It facilitates the use of pre-trained Transformers models for various tasks such as text classification.

To use Simple Transformers for text classification, perform the following steps.

1. Install transformers and simpletransformers

```
!pip install --quiet transformers --upgrade
!pip install --quiet simpletransformers
``` 

2. Obtain a dataset and put into a pandas dataframe. It is recommended that the dataframe should contain two columns: **text** column and **labels** column.
```
import pandas as pd
df = pd.read_csv('dataset-file.csv')
df.columns = ['text', 'labels']
```

3. Divide the dataset into 3 parts: train/test/validation

```
from sklearn.model_selection import train_test_split
df_train, df_test_val = train_test_split(df, test_size=0.6)
df_test, df_val = train_test_split(df_test_val, stratify=y, test_size=0.5)
```


# References:

## Research articles

* something

## Blogs

* Simple Transformers — Introducing The Easiest Way To Use BERT, RoBERTa, XLNet, and XLM (https://towardsdatascience.com/simple-transformers-introducing-the-easiest-bert-roberta-xlnet-and-xlm-library-58bf8c59b2a3)
* Simple Transformers on Github (https://github.com/ThilinaRajapakse/simpletransformers)
* How to use train_test_split in a variety of ways (https://stackoverflow.com/questions/24147278/how-do-i-create-test-and-train-samples-from-one-dataframe-with-pandas)