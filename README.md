# Overview
This an implementation of a miniGPT using a decoder only transformer architecture. I used character level tokenization since it produces less vocabulary size and is straightforward to implement. And I used Tiny Shakespeare dataset for training and was able to make the model generate some proper words at 42 million parameter count.

---

# Architecture

<img src = https://substackcdn.com/image/fetch/$s_!aFv8!,f_auto,q_auto:good,fl_progressive:steep/https%3A%2F%2Fsubstack-post-media.s3.amazonaws.com%2Fpublic%2Fimages%2F0cad60e3-cec7-4bfa-9ad1-356b6d181f7c_1640x862.png width = "45%">

## Specifications
For this project:

**Postional Encoding**: Learnable Embedding with max size depending upon `max_block_size`.

**Feed Forward Network**: A stack of Linear and GELU layers.

**Context Window Size**: In practice, it's good to put it equal to `max_block_size`.

---

# Training

The transformer is trianed in a similar way to normal networks (predict, loss, step) after you develop the shape of data to be trained on.

The text data is arranged in dataset as:

<img src = "./dataset_spec.png" width = 350>

After passing features through network, the logits and targets need to be shaped as:

- Targets need to be flattened as: `Batch, Seq_len` -> `Batch*Seq_len`
- Logits need to be flattened as: `Batch, Seq_len, vocab_size` -> `Batch*Seq_len, vocab_size`

Now we can plug those both in loss function, call backward pass, and step the optimizer afterwards.

---

# Inference

For inference, there are multiple ways to choose our token from the output of the model i.e. (the common ones):
- Greedy Decoding
- Top-K Sampling

I've implemented both of these in `utils.py`.

It can be seen that greedy decoding has the same output everytime for the same prompt, whereas due to the nature of top-k sampling the output generated using it is different every time.

An important point about inference is regarding `max_tokens`,  in general, max tokens parameter should be chosen less than or equal to the max block size the model was initialised with. But if the sequence-length/context window in training dataset is less than max block size, then the model will only produce meaningful output uptill the context window size, since it only dealt with or trained positions ranging from `0` to `context_window_size - 1`.

---

# Visualizations

Cosine Similarity between punctuation token embeddings: 

<img src = "./punctuation_embed.png" width = 350>

# How to run this Repository

- Install necessary packages.
- Clone the repo
- Put your dataset in a `.txt` file in the root folder.
- Run `train.py` and then `inference.py`

---

# References

- **Paper:** Improving Language Understanding by Generative Pre-Training
- **Authors:** Alec Radford, Karthik Narasimhan, Tim Salimans, and Ilya Sutskever.
- **Link:** [OpenAI Paper](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)

