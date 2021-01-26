### XLM-R

Instead of treating each language independently, a multilingual model is pre-trained on text from mixed languages. XLM-R is a multilingual model introduced by Facebook. It stands for Cross-Language Model -- Reberta.

XLM-R was pre-trained on Wikipedia and Common Crawl data of 100 different languages.

**Using XLM-R for text classification**
* Install transformers

`!pip install transformers --quiet`

* Install sentencepiece

`!pip install sentencepiece --quiet`

* Import libraries

`from transformers import XLMRobertaTokenizer`

`from transformers import XLMRobertaForSequenceClassification`

* Load the tokenizer from the HuggingFace.io

`xlmr_tokenizer = XLMRobertaTokenizer.from_pretrained("xlm-roberta-base")`

* Load the model

`xlmr_model = XLMRobertaForSequenceClassification.from_pretrained("xlm-roberta-base", num_labels=3)`

* Fine-tune the pre-trained model with a domain dataset.


### References:
* How to Apply BERT to Arabic and Other Languages: Multilingual (XLM-Roberta) versus Monolingual (Arabic BERT) approaches, and how Machine Translation can help (https://towardsdatascience.com/how-to-apply-bert-to-arabic-and-other-languages-5c3410ddd787)
* XLM-R: State-of-the-art cross-lingual understanding through self-supervision (https://ai.facebook.com/blog/-xlm-r-state-of-the-art-cross-lingual-understanding-through-self-supervision/)

