# Introduction

## TextDataLoaders
 
TextDataLoaders is a wrapper class of several DataLoaders with factory methods for NLP problems. There are three factory methods for creating a dataloader.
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

# References:

## Research articles

## Blogs

* Tutorials (https://docs.fast.ai/tutorial.html)
* TextDataLoaders (https://docs.fast.ai/text.data.html#TextDataLoaders)
* Introduction to NLP using Fastai2 and ULMFiT (https://www.kaggle.com/harish3110/introduction-to-nlp-using-fastai2-and-ulmfit)
* Transfer learning in text (https://docs.fast.ai/tutorial.text.html)
* Issue with TextDataLoaders (fast.ai v2) (https://forums.fast.ai/t/issue-with-textdataloaders-fast-ai-v2/82122)
* DataBlock tutorial for text (https://docs.fast.ai/tutorial.datablock.html#Text)