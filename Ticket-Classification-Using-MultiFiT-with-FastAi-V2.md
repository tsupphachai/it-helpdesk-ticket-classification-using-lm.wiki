# Introduction

**MultiFiT** is a multilingual text classification based on **ULMFiT**. It has been trained on 100-labeled documents on the target language.

Existing methods for cross-lingual NLP tasks are;
* Parallel data across languages which is a corpus of documents with exactly the same content, but written in different languages.
* A shared vocabulary that is common across multiple languages

**A zero-shot transfer capability** in multilingual BERT -- given only labels in **high-resource** language such as English, a transfer learning to another (**low-resource**) language can be achieved without any training data in that language.
  * A disadvantage of the zero-shot transfer approach is that if the target language is very different from the source language, it may perform poorly.

MultiFiT approach differs from the current mainstream NLP models.
* It is NOT built on BERT.
* It leverages a more efficient variant of an LSTM architecture.
* It emphasize having nimble monolingual models versus a monolithic cross-lingual model.

MultiFiT extends ULMFiT in the following ways.
* It utilizes **subword tokenization (SentencePiece)** rather than words -- **SentencePiece** subword tokenization in FastAi text package.
* It employs **Quasi-Recurrent Neural Network (QRNN)** instead of (Average-Stochastic Gradient Descent (SGD) Weight-Dropped LSTM) **AWD-LSTM** used in ULMFit. QRNN is a balance between CNN and LSTM.
* It uses a **cosine variant of the one-cycle policy** rather than a slanted-triangular learning rate schedule and gradual freezing used in ULMFiT. Both are available in FastAi.
* It uses **label smoothing** that transforms one-hot labels to a smoother distribution.

**Text classification procedure based on ULMFiT/MultiFiT**
1. Create/download a pre-trained language model of a high-resource language such as English.
2. Fine-tune the pre-trained language model with a target dataset (training+testing without labels) based on a zero-shot transfer. This step is called **self-supervised**.
3. Fine-tune a classification model with the training dataset.
4. Evaluate the classification model on the test dataset.

# Word/Subword/Character Tokenization

Text or a sentence is a sequence of words/subwords/characters. Machine-learning algorithms are typically not capable of handling anything other than numbers. As a result, textual data must be converted into numbers before it can be fed into a machine-learning algorithm.

A typical procedure for representing text data as numbers is:
* **Step #01**: **Tokenization** -- Divide text data into tokens (words, subwords, or characters). Create a vocabulary or a corpus of all tokens of interest. Tokens that are not of interest are tagged by a special tag as unknown tokens. Put all of them into a bucket.
* **Step #02**: **Numericalization** -- Map each word/subword/character to a numerical token. Then, create a dictionary of words and store this mapping. Accordingly, every text is converted to a list of numbers.
* **Step #03**: **Padding** -- Since sentences in a text corpus are usually not in the same length. In order to feed text sentences into a neural network, they must be the same length. Therefore, length of input must be specified. Then, shorter sentences are padded with special tokens, and longer sentences are truncated.

In addition, some text pre-processing tasks are performed during the above steps such as lowercasing all text, dealing with punctuation as separate tokens, understanding capitalization, etc. In FastAi, some special tags are created for text pre-processing as follows.
* **xxpad**: For padding, this is the standard token that’s used.
* **xxunk**: When an oov (out of vocabulary) word is encountered, this token is used to replace that word.
* **xxbos**: At the start of every sentence, this is a token which indicates the start/beginning of a sequence.
* **xxmaj**: If a word is capitalised or title cased, this token is prefixed to capture that information.
* **xxrep**: If a word is repeated, then in the tokenized representation, we will have that word followed by xxrep token followed by number of repetitions.

# References

## Research articles
* Julian Martin Eisenschlos, Sebastian Ruder, Piotr Czapla, Marcin Kardas, Sylvain Gugger, Jeremy Howard, "**_MultiFiT: Efficient Multi-lingual Language Model Fine-tuning_**," (https://arxiv.org/abs/1909.04761)

## Blogs

* Efficient multi-lingual language model fine-tuning (https://nlp.fast.ai/classification/2019/09/10/multifit.html)
* MultiFiT on Github (https://github.com/n-waves/multifit)
* Censoring toxic comments using fastai v2 with a multi-label text classifier (https://towardsdatascience.com/censoring-toxic-comments-using-fastai-v2-with-a-multi-label-text-classifier-12688157d0e6)
* Khmer Language Model Using ULMFiT (https://medium.com/@phylypo/khmer-language-model-using-ulmfit-b0f8ca4e15be)
* Tutorial on Text Classification (NLP) using ULMFiT and fastai Library in Python (https://www.analyticsvidhya.com/blog/2018/11/tutorial-text-classification-ulmfit-fastai-library/)

## Youtube videos
* ULMFit for non-English Languages (NLP Video 10) (https://www.youtube.com/watch?v=MDX_x6rKXAs&list=PLtmWHNX-gukKocXQOkQjuVxglSDYWsSh9&index=10)
* A walk with fastai2 - Text - Lesson 1 (https://www.youtube.com/watch?v=hfcqvWmQ1Jw)
* An overview of fastai2 (https://www.youtube.com/watch?v=bHVqO5YyNbU)

