# Technical Background

**BERT** is a language representation model from Google AI. It uses a multi-layer bidirectional Transformer encoder.

**mBERT** is a multi-lingual version of Bidirectional Encoder Representations from Transformers (BERT). 

## Thai language models from HuggingFace

* Thai language models are available from HuggingFace.

# Colab Notebook

## Environmental Setup

* Install pythainlp -- May need to restart runtime. So, it should be installed first.

```
!pip -q install pythainlp[full]
```

* Install transformers

```
!pip -quiet install transformers --upgrade
```

* Install simple transformers

```
!pip -q install simpletransformers
```

* Mount Google Drive
```
from google.colab import drive
drive.mount('/content/gdrive')
```

* change directory to where the dataset is stored.

```
import os
os.chdir('/content/gdrive/My Drive/Colab Notebooks/mylanguage-models/')
os.getcwd()
```

* Change runtime type in Google Colab notebook to GPU

```
Runtime -> Change runtime type --> GPU
```

* Check GPU utilization for Nvidia board using Nvidia System Management Interface (nvidia-smi)

```
!nvidia-smi
```

* Check whether torch is available -- The output should be **True**.

```
import torch
torch.cuda.is_available()
```

## Data preparation

* Import basic packages

```
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
%matplotlib inline
```

* Read the ticket dataset from a file. We will use the simplest pre-processed data set with only custom name removal.

```
df = pd.read_csv('dataset/helpdesk-tickets/ticket-preprocessing+name-cleansing-31Jan2021.csv')
df.head()
```

* Select only 'Processed_Title' and 'Target' columns

```
mydf = df[df['Processed_Title', 'Target']].copy()
```

* Rename the dataset columns to 'text' and 'labels' to follow BERT format

```
mydf.rename(columns={'Processed_Title':'text', 'Target':'labels'}, inplace=True)
```

* Find number of labels

```
num_labels = len(np.unique(np.array(train_tv_df['labels'])))
print(num_labels)
```

* Divide the dataset into train/test/validation in the ratios: 60/20/20

```
from sklearn.model_selection import train_test_split`
train_eval_df, test_df = train_test_split(mydf, stratify=mydf['labels'], test_size=0.20, random_state=2021)
train_val_df.shape, test_df.shape
```

* Divide the train_val_df set into train_df and val_df

```
train_df, val_df = train_test_split(train_val_df, stratify=mydf['labels'], test_size=0.25, random_state=2021)
train_df.shape, val_df.shape
```

## Fine-tune the pre-trained Thai language model with a custom dataset (ticket dataset)

* Set a pre-trained Thai language model

```
pretrained-model = "monsoon-nlp/bert-base-thai" #@param['monsoon-nlp/bert-base-thai', 'bert-base-multilingual-uncased', 'Geotrend/bert-base-th-cased']
```

* Import classification package from simpletransformers

```
from simpletransformers.classification import ClassificationModel, ClassificationArgs
import sklearn
```

* Set model arguments

```
model_args={
    "reprocess_input_data":True,
    "train_batch_size":32,
    "use_early_stopping":True,
    "early_stopping_delta":0.01,
    "early_stopping_metric":"mcc",
    "early_stopping_metric_minimize":False,
    "early_stopping_patience":5,
    "evaluate_during_training_steps":500,
    "fp16":False,
    "overwrite_output_dir":True,
    "use_cached_eval_features":False,
    "max_seq_length":256,
    "no_cache":True,
    "num_train_epochs":3,
    "custom_parameter_groups":[{
        "params":["classifier.weight", "bert.encoder.layer.10.output.dense.weight"],
        "lr":1e-2
    }]
}
```

* Define a classification model

```
model = ClassificationModel(
    "bert",
    pretrained-model,
    use_cuda=torch.cuda.is_available(),
    args=model_args,
    num_labels=num_labels
)
```



# References

## Research articles:
* Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova, "_**BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding**_," (https://arxiv.org/abs/1810.04805)

## Blogs:
* MultilingualToxicComment(mBERT,XLM-R,transformers) at https://www.kaggle.com/falsedmitry/multilingualtoxiccomment-mbert-xlm-r-transformers)