# Transformer


A complete Encoder–Decoder Transformer is implemented in PyTorch following the architecture proposed in “Attention Is All You Need”, where sequence modeling is handled entirely through self-attention instead of recurrence. The model consists of a stacked encoder that builds contextual representations of the input sentence and a decoder that generates the target sequence token by token using masked self-attention and cross-attention over the encoder output.

The system is trained on the English–Spanish parallel dataset from `Helsinki-NLP/opus_books`, where each training example pairs an English sentence with its corresponding Spanish translation. During training, the model learns to minimize prediction error in a Seq2Seq setup using teacher forcing, allowing the decoder to condition on ground-truth previous tokens for stable learning.

Training and inference are performed on GPU to efficiently handle the computational cost of multi-head attention and deep stacked layers. After training, the model can be used for neural machine translation by autoregressively generating Spanish text from an English input sentence.

To run the project:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python transformey.py
```


<img src="transformer.png" width="500" height="700">