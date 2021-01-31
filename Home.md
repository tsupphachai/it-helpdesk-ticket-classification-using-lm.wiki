This project is a comparative study on Thai-English IT helpdesk ticket classification using language models
* [mBERT in Simple Transformers](mBERT-in-Simple-Transformers)
* [XLM-R in Simple Transformers](XLM-R-in-Simple-Transformers)
* [ULMFiT with FastAi version 2](ULMFiT-with-FastAI-version-2)

The performance of [bags-of-words model with TF*IDF](Bags-of-words-Model-with-TFIDF) is used as a baseline performance. 

## Technical Background
* [Transformers in NLP](Transformers-in-NLP)
* [Simple Transformers](Simple-Transformers)
* HuggingFace
* FastAI


## Dataset

The dataset is retrieved from IT helpdesk software application in a private company.


## Data pre-processing

### Data pre-processing for a bags-of-words model

* Mount Google Drive

`from google.colab import drive`

`drive.mount('/content/gdrive')`

* Change the current working directory to where the dataset is stored in Google Drive

`import os`

`os.chdir('/content/gdrive/My Drive/Colab Notebooks/mylanguage-models/')`

`os.getcwd()`

* Import basic packages

`import numpy as np`

`import pandas as pd`

`import matplotlib.pyplot as plt`

`%matplotlib inline`

* Install PythaiNLP

`!pip install pythainlp[full]`

* Check the version of PythaiNLP

`import pythainlp`

`print(pythainlp.__version__)`



### Data pre-processing for language models