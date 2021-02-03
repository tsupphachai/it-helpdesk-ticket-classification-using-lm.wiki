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
* It employs **Quasi-Recurrent Neural Network (QRNN)** instead of AWD-LSTM used in ULMFit. QRNN is a balance between CNN and LSTM.
* It uses a **cosine variant of the one-cycle policy** rather than a slanted-triangular learning rate schedule and gradual freezing used in ULMFiT. Both are available in FastAi.
* It uses **label smoothing** that transforms one-hot labels to a smoother distribution.

**Text classification procedure based on ULMFiT/MultiFiT**
1. Create/download a pre-trained language model of a high-resource language such as English.
2. Fine-tune the pre-trained language model with a custom dataset (training+testing without labels) based on a zero-shot transfer.
3. Fine-tune a classification model with the training dataset
4. Evaluate the classification model on the test dataset.

# References

## Research articles
* Julian Martin Eisenschlos, Sebastian Ruder, Piotr Czapla, Marcin Kardas, Sylvain Gugger, Jeremy Howard, "**_MultiFiT: Efficient Multi-lingual Language Model Fine-tuning_**," (https://arxiv.org/abs/1909.04761)

## Blogs

* Efficient multi-lingual language model fine-tuning (https://nlp.fast.ai/classification/2019/09/10/multifit.html)
* MultiFiT on Github (https://github.com/n-waves/multifit)
* Censoring toxic comments using fastai v2 with a multi-label text classifier (https://towardsdatascience.com/censoring-toxic-comments-using-fastai-v2-with-a-multi-label-text-classifier-12688157d0e6)

