# Introduction

## TextDataLoaders
 
**TextDataLoaders** is a wrapper class of several DataLoaders with factory methods for NLP problems. There are three factory methods for creating a dataloader.
* TextDataLoaders.from_folder()
```
path = untar_data(URLs.IMDB)
dls = TextDataLoaders.from_folder(path)
dls.show_batch(max_n=3)
```
* TextDataLoaders.from_df()
```
path = untar_data(URLs.IMDB_SAMPLE)
dls = TextDataLoaders.from_df(df, path=path, text_col='text', label_col='label', valid_col='is_valid')
dls.show_batch(max_n=3)

dls = TextDataLoaders.from_df(df, path=path, text_col='text', is_lm=True, valid_col='is_valid')
dls.show_batch(max_n=3)
```
* TextDataLoaders.from_csv()
```
dls = TextDataLoaders.from_csv(path=path, csv_fname='texts.csv', text_col='text', label_col='label', valid_col='is_valid')
dls.show_batch(max_n=3)
```

## DataBlock

**DataBlock** is a high-level and expressive API for data loading. It acts as a template for loading data. After a DataBlock is created, it can used to create a dataloader. For text data, a DataBlock is created from TextBlock.

```
db_lm = DataBlock(blocks=TextBlock.from_df('text', is_lm=True),
                    get_x=ColReader('text'),
                    splitter=ColSplitter())
```
Then, db_lm is used to create a dataloader as follows. We can see that DataBlock is just a template. It does not specify any specific source of data. It specify only the source type which is a dataframe.
```
dls_lm = db_lm.dataloaders(df, bs=64, seq_len=72)
dls_lm.show_batch(max_n=6)
```

## Demonstration example

### Dataset
* Coronavirus tweets NLP (https://www.kaggle.com/datatattle/covid-19-nlp-text-classification/data)

### Procedure
1. Download the dataset from https://www.kaggle.com/datatattle/covid-19-nlp-text-classification/data. After unzipping the downloaded dataset file, it contains two files, '**Corona_NLP_train.csv**' and '**Corona_NLP_test.csv**'

2. Upload two dataset files into Google Drive

3. Create a new Google Colab notebook.

4. Mount Google Drive
```
from google.colab import drive
drive.mount('/content/gdrive')
```

5. Change directory to where the dataset files are stored in Google Drive
```
import os
os.chdir('/content/gdrive/My Drive/Colab Notebooks/mylanguage-models')
os.getcwd()
```

6. Install FastAi2

```
!pip install fastai --quiet --upgrade
```

7. Check the installed version of fastai2
```
import fastai
print(fastai.__version__)
```

8. Since text in the dataset files is not utf8 and fastai2 does not support text that is not utf8, we will use pandas dataframe to read the text data first.
```
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
%matplotlib inline
```

```
df_train = pd.read_csv('dataset/corona-tweets/Corona_NLP_train.csv', encoding='latin-1')
df_train.head()
```

9. Create a dataloader for fine-tuning a pre-trained language model -- Observe **is_lm=True **parameter.

```
dls_lm = TextDataLoaders.from_df(df_train, text_col='OriginalTweet', is_lm=True)
dls_lm.show_batches(max_n=3)
```

10. Create a dataloader for fine-tuning a classification model -- Observe that there is not **is_lm=True** parameter, but there is **label_col** parameter.
```
dls_clas = TextDataLoaders.from_df(df_train, text_col='OriginalTweet', labe_col='Sentiment')
dls_clas.show_batches(max_n=3)
```

# References:

## Research articles

## Blogs

* Tutorials (https://docs.fast.ai/tutorial.html)
* TextDataLoaders (https://docs.fast.ai/text.data.html#TextDataLoaders)
* Introduction to NLP using Fastai2 and ULMFiT (https://www.kaggle.com/harish3110/introduction-to-nlp-using-fastai2-and-ulmfit)
* Transfer learning in text (https://docs.fast.ai/tutorial.text.html)
* Issue with TextDataLoaders (fast.ai v2) (https://forums.fast.ai/t/issue-with-textdataloaders-fast-ai-v2/82122)
* DataBlock tutorial for text (https://docs.fast.ai/tutorial.datablock.html#Text)
* fastai and the New DataBlock API (https://muellerzr.github.io/fastblog/datablock/2020/03/21/DataBlockAPI.html)
* Make code Simple with DataBlock api part1 (https://kirankamath.netlify.app/blog/fastais-datablock-api/)
* Censoring toxic comments using fastai v2 with a multi-label text classifier (https://towardsdatascience.com/censoring-toxic-comments-using-fastai-v2-with-a-multi-label-text-classifier-12688157d0e6)