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
* Examples -- transformers 4.2.0 (https://huggingface.co/transformers/examples.html)
* HuggingFace's transformers (https://github.com/huggingface/transformers)
* Fine-tuning XLNet language model to get better results on text classification (https://medium.com/analytics-vidhya/fine-tuning-xlnet-language-model-to-get-better-results-on-text-classification-8dfb96eb49ab)
* Read this at https://huggingface.co/transformers/notebooks.html
* XLNet Fine-Tuning Tutorial with PyTorch (https://mccormickml.com/2019/09/19/XLNet-fine-tuning/)
* BERT text classification at https://mccormickml.com/2019/09/19/XLNet-fine-tuning/
* The Illustrated Transformer at http://jalammar.github.io/illustrated-transformer/
* What is attention: Visualizing A Neural Machine Translation Model (Mechanics of Seq2seq Models With Attention) at (https://jalammar.github.io/visualizing-neural-machine-translation-mechanics-of-seq2seq-models-with-attention/)
* READ THIS BLOG ---> BERT Fine-Tuning Tutorial with PyTorch (https://mccormickml.com/2019/07/22/BERT-fine-tuning/)
* Arabic GPT2 model (small): Text Generation + Arabic Text Classification (https://colab.research.google.com/drive/1mRl7c-5v-Klx27EEAEOAbrfkustL4g7a#scrollTo=HJD1A-b4Ka7X)
* How to pre-train English-Thai for Cross-Lingual XLM-R at https://github.com/facebookresearch/XLM
* Cross Lingual Models( XLM-R ) at https://medium.com/@aman.anand54321/cross-lingual-models-xlm-r-7d557302698b

