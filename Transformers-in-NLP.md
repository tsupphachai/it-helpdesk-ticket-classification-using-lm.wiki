## Transformers in NLP

**Sequence-to-sequence (Seq2seq) architecture** is a neural net that transforms a given sequence of elements, such as a sequence of words in a sentence, into another sequence. A good application of this architecture is a language translation where a sequence of words in a sentence in one language is transformed to a sequence of different words in another language.

A popular choice of this type of model is **Long-Short-Term-Memory (LSTM)**-based model.


**Attention** mechanism is ...

**Transformer** is a neural network architecture introduced by Vaswani et al. in "**_Attention Is All You Need_**" paper. Transformer architecture is similar to Sequence-to-Sequence architecture such that it consists of two main parts: Encoder and Decoder. The difference is that Transformer does not imply any Recurrent Neural Network. That is, it does not require a sequence of elements be processed in order. Therefore, transformer allows parallism. Transformer utilizes **attention** mechanism.

Transformer architecture is behind many recent NLP development including **Google's BERT**.

**An evolution of NLP language model**
* Sequence-to-sequence model -> Recurrent Neural Network (RNN) -based sequence-to-sequence model -> Sequence-to-sequence model with attention mechanism -> BERT

## References
### Research articles:
* Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, Illia Polosukhin,"_**Attention Is All You Need**_," https://arxiv.org/abs/1706.03762.
* Minh-Thang Luong Hieu Pham Christopher D. Manning, "****Effective Approaches to Attention-based Neural Machine Translation****," https://nlp.stanford.edu/pubs/emnlp15_attn.pdf
* Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova, "_**BERT: BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding**_," https://arxiv.org/abs/1810.04805.
### Blogs:
* How do Transformers Work in NLP? A Guide to the Latest State-of-the-Art Models at https://www.analyticsvidhya.com/blog/2019/06/understanding-transformers-nlp-state-of-the-art-models/
* What is a Transformer? at https://medium.com/inside-machine-learning/what-is-a-transformer-d07dd1fbec04
* Transformers (State-of-the-art Natural Language Processing) at https://towardsdatascience.com/transformers-state-of-the-art-natural-language-processing-1d84c4c7462b
* The Illustrated Transformer at http://jalammar.github.io/illustrated-transformer/
* Visualizing A Neural Machine Translation Model (Mechanics of Seq2seq Models With Attention) at https://jalammar.github.io/visualizing-neural-machine-translation-mechanics-of-seq2seq-models-with-attention/