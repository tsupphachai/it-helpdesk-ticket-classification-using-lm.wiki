# Technical Background

**BERT** is a language representation model from Google AI. It uses a multi-layer bidirectional Transformer encoder.

**mBERT** is a multi-lingual version of Bidirectional Encoder Representations from Transformers (BERT). 


# Colab Notebook

## Environmental Setup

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


# References

## Research articles:
* Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova, "_**BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding**_," (https://arxiv.org/abs/1810.04805)

## Blogs:
* MultilingualToxicComment(mBERT,XLM-R,transformers) at https://www.kaggle.com/falsedmitry/multilingualtoxiccomment-mbert-xlm-r-transformers)