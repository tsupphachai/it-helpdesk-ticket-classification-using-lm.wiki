# Introduction

## Using ULMFiT FastAi2 for Text Classification can be divided into the following steps.
1. Load a pre-trained language model.
2. Load the dataset and divide it into training, test, and validation sets.
2. Fine-tune the pre-trained language model with a custom training dataset (without labels).
3. Fine-tune the classification model with a custom training set and validation set (with labels).
4. Apply the fine-tuned classification model to the test set.

## Dataloaders in Fastai V2

Fastai2 approach creates dataloaders beyond the usual input-target pairs.

Fastai2 high-level API consists of two main components: **(i) DataBlock** and **(ii) Learner**.

# Environmental Setup

* Install pythainlp -- Need to restart the runtime. Therefore, it should be the first to be installed.

`!pip install --quiet pythainlp[full]`

* Check the current version of PythaiNLP -- It should be 2.2.6.

`import pythainlp`

`print(pythainlp.__version__)`

* Mount Google Drive

`from google.colab import drive`

`drive.mount('/content/gdrive')`

* Change directory to where the dataset is stored

`import os`

`os.chdir('/content/gdrive/My Drive/Colab Notebooks/mylanguage-models')`

`os.getcwd()`

* Change runtime type in Google Colab notebook to GPU

`Runtime -> Change runtime type -> GPU`

* Check the GPU performance assigned by Google Colab using Nvidia System Management Interface

`!nvidia-smi`

* Check if torch is available -- The output should be True.

`import torch`

`torch.cuda.is_available()`

* Install fastai2

`!pip --quiet install fastai --upgrade`

* Check the version of fastai. The latest version is 2.2.5

`import fastai`

`print(fastai.__version__)`

# Prepare a target dataset

* Import basic packags
```
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
%matplotlib inline
```

* Read the target dataset from a file.
```
df = pd.read_csv('dataset/helpdesk-tickets/ticket-preprocessing+name-cleansing-31Jan2021.csv')
df.head()
```

* Tokenize each textual ticket in the target dataset using Thai2Fit tokenizer and put the result in 'text' column

```
from pythainlp.tokenize import THAI2FIT_TOKENIZER
df['text'] = df['Title'].apply(lambda x: ' '.join(THAI2FIT_TOKENIZER.word_tokenize(x)))
```

* Map textual target class labels into numerical labels and put the result in 'labels' column

```
scale_mapper = {'Identity':0, 'Computers':1, 'Applications':2, 'Office 365':3, 'Printer/MFD':4, 'Network':5, 'OutOfScope':6}
df['labels'] = df['Target'].replace(scale_mapper)
```

* Recheck the mapped results
```
df[['text', 'labels']].head()
```

* Split the target dataset into train and test with the 80:20 ratio -- The result should be ((9253, 6), (2314, 6)).

```
from sklearn.model_selection import train_test_split

df_train, df_test = train_test_split(df, stratify=df['labels'], test_size=0.2, random_state=2021)
df_train.shape, df_test.shape
```

* Find the number of labels -- The result should be 7.
```
num_labels = df['labels'].nunique()
print(num_labels)
```

# Begining ULMFiT procedure


## Load a pre-trained language model

* Import and download related packages
```
from fastai.basics import *
from fastai.text.all import *

#This import statement will download wiki-lm_lstm corpus and wiki_itos-lstm corpus
from pythainlp.ulmfit import *
```

* Define a text dataloader for a language model learner

```
#dls_lm = TextDataLoaders.from_df(df, text_col='text', is_lm=True)
dls_lm = TextDataLoaders.from_df(df, text_col='text', is_lm=True, vocab=thwiki_vocab)
```

* Show the number of words in the text data loader -- 2056
```
len(dls_lm.vocab)
```

* Display top 5 rows in the text dataloader
```
dls_lm.show_batch(max_n=5)
```

* Define a language model learner with the text dataloader of the target dataset.
```
#https://docs.fast.ai/text.learner.html#language_model_learner
config = dict(emb_sz=400, n_hid=1550, n_layers=4, pad_token=1, tie_weights=True, out_bias=True,
             output_p=0.25, hidden_p=0.1, input_p=0.2, embed_p=0.02, weight_p=0.15)

trn_args = dict(drop_mult=0.3, alpha=2, beta=1)#remove 'clip=0.12' parameter from this line

learn_lm = language_model_learner(dls_lm, AWD_LSTM, config=config, pretrained=False, **trn_args, metrics=[accuracy, Perplexity()]).to_fp16()
```

* Load Thai Wikipedia pre-trained model
```
learn_lm.load_pretrained(THWIKI_LSTM['wgts_fname'], THWIKI_LSTM['itos_fname'])
```

## Fine-tune the pre-trainned language model with the whole target dataset (train+test)

* Plot the learning rate and loss -- SuggestedLRs(lr_min=0.15848932266235352, lr_steep=0.05754399299621582)
```
learn_lm.lr_find()
```

* Fine-tune the pre-trained language model for 1 epoch at the learning rate = 2e-2
```
learn_lm.fine_tune(1, 2e-2)
```

* Unfreeze all layers in AWD_LSTM architecture and apply one-cycle to fine-tune the pre-trained language model for 4 epoch at the learning rate = 1e-3
```
learn_lm.unfreeze()
learn_lm.fit_one_cycle(4, 1e-3)
```

* Save the encoder to be used in a downstream task such as classification
```
learn_lm.save_encoder('finetuned_language_model_encoder')
```

## Create a classification model

* Define a text dataloader for fine-tuning a classification model
```
#https://docs.fast.ai/text.learner.html#text_classifier_learner
dls_clf = TextDataLoaders.from_df(df_train, text_col='text', label_col='labels')
#dls_clf = TextDataLoaders.from_df(df_train, text_col='text', label_col='labels', vocab=thwiki_vocab)
```

* Define a classification model learner
```
learn_clf = text_classifier_learner(dls_clf, AWD_LSTM, drop_mult=0.5, metrics=accuracy_multi).to_fp16()
```

* Load the encoder from the previous step
```
learn_clf = learn_clf.load_encoder("finetuned_language_model_encoder")
```

* Show the classification model architecture
```
learn_clf.model
```

## Fine-tune the classification model with the target training dataset -- with gradual unfreezing and slanted...

* Fine-tune the classification model with 1 epoch
```
learn_clf.fit_one_cycle(1, 1e-2)
```

* Unfreeze the last 2 layers and fine-tune.
```
#Applying gradual unfreezing of one layer after another
learn_clf.freeze_to(-2)
learn_clf.fit_one_cycle(1, slice(1e-3/(2.6**4), 1e-2))
```

* Unfreeze the last 3 layers and fine tune.
```
learn_clf.freeze_to(-3)
learn_clf.fit_one_cycle(2, slice(1e-3/(2.6**4), 3e-3))
```

* Unfreeze all layers and fine tune.
```
learn_clf.unfreeze()
learn_clf.fit_one_cycle(2, slice(1e-3/(2.6**4), 3e-3))
```

* Save the fine-tuned classification model
```
learn_clf.save('finetuned_classification_model')
```


## Perform classifications on the target test set.


## Print the performance


# References:

## Research articles

## Blogs
* Introduction to NLP using Fastai (https://harish3110.github.io/through-tinted-lenses/natural%20language%20processing/sentiment%20analysis/2020/06/27/Introduction-to-NLP-using-Fastai.html)
* Advanced dataloaders with fastai2 (https://towardsdatascience.com/advanced-dataloaders-with-fastai2-ecea62a7d97e)
* Sentiment Classification วิเคราะห์รีวิวหนัง IMDB แง่บวก แง่ลบ ด้วย AWD_LSTM Deep Neural Network เทรนแบบ ULMFiT Transfer Learning – NLP ep.8 (https://www.bualabs.com/archives/3087/sentiment-classification-deep-learning-imdb-movie-reviews-positive-negative-deep-neural-network-awd-lstm-ulmfit-nlp-ep-8/)
* Sentiment Analysis คืออะไร สอน Sentiment Analysis วิเคราะห์ความรู้สึก จากรีวิวหนัง IMDB ด้วย ULMFiT – Sentiment Analysis ep.1 (https://www.bualabs.com/archives/926/sentiment-analysis-imdb-movie-review-ulmfit-sentiment-analysis-ep-1/)
* https://docs.fast.ai/tutorial.datablock.html (https://docs.fast.ai/tutorial.datablock.html)