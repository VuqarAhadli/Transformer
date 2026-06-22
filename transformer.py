from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.normalizers import Sequence, Lowercase
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDec 
from datasets import DatasetDict
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
import math
import torch
import torch.nn as nn


dataset = load_dataset(
    'Helsinki-NLP/opus_books',
    'en-es'
)

print(dataset)

print(dataset['train'][93469])


def extract_text(example):
  return {
      'source_text': example['translation']['en'],
      'target_text': example['translation']['es']
  }



dataset = dataset.map(
    extract_text,
    remove_columns=dataset['train'].column_names
)

print(dataset)

print(dataset['train'][3])

special_tokens = [
    '<pad>',
    '<unk>',
    '<sos>',
    '<eos>'
]

tokenizer = Tokenizer(
    BPE(unk_token='<unk>')
)

tokenizer.pre_tokenizer = ByteLevel(
    add_prefix_space=False
)

trainer = BpeTrainer(
    vocab_size=16_000,
    min_frequency=2,
    special_tokens=special_tokens,
    initial_alphabet=ByteLevel.alphabet(),
    show_progress=True
)


def get_training_corpus(batch_size=1000):
  train_data = dataset['train']

  for start_index in range(0, len(train_data), batch_size):
    batch = train_data[start_index:start_index + batch_size]

    english_texts = batch['source_text']
    spanish_texts = batch['target_text']

    yield english_texts + spanish_texts



tokenizer.train_from_iterator(
    get_training_corpus(),
    trainer=trainer,
    length=len(dataset['train']) * 2
)

print(tokenizer.get_vocab_size())

example_text = "I love eating chocolate."

encoded = tokenizer.encode(example_text)
print(f"Tokens: {encoded.tokens}\nIDs: {encoded.ids}")

tokenizer.decoder = ByteLevelDec()

decoded = tokenizer.decode(encoded.ids)

print(decoded)

PAD_ID = tokenizer.token_to_id('<pad>')
UNK_ID = tokenizer.token_to_id('<unk>')
SOS_ID = tokenizer.token_to_id('<sos>')
EOS_ID = tokenizer.token_to_id('<eos>')

def encode_row(row):
  source_ids = (
      tokenizer.encode(row['source_text']).ids + [EOS_ID]
  )

  full_target_ids = [
      SOS_ID,
      *tokenizer.encode(row['target_text']).ids,
      EOS_ID ]

  decoder_input_ids = full_target_ids[:-1] # drop last

  label_ids = full_target_ids[1:] # drop first

  # teacher forcing method

  return {
      'source_ids': source_ids,
      'decoder_input_ids': decoder_input_ids,
      'label_ids': label_ids
  }


print(dataset['train'].column_names)

tokenized_dataset = dataset.map(
    encode_row,
    remove_columns=dataset['train'].column_names
)

print(tokenized_dataset)


print(tokenized_dataset['train'][4])

split_dataset = tokenized_dataset['train'].train_test_split(
    test_size=0.2,
    seed=42
)

validation_test_split = split_dataset['test'].train_test_split(
    test_size=0.5,
    seed=42
)

tokenized_dataset = DatasetDict({
    'train': split_dataset['train'],
    'validation': validation_test_split['train'],
    'test': validation_test_split['test']
})

print(tokenized_dataset)

MAX_SORUCE_LENGTH = 128
MAX_TARGET_LENGTH = 128

def collate_fn(rows):
  source_sequences = []
  decoder_input_sequences = []
  label_sequences = []

  for row in rows:
    source_ids = list(
        row['source_ids'][:MAX_SORUCE_LENGTH]
    )

    if source_ids and source_ids[-1] != EOS_ID:
      source_ids[-1] = EOS_ID

    decoder_input_ids = list(row['decoder_input_ids'][:MAX_TARGET_LENGTH])

    label_ids = list(row['label_ids'][:MAX_TARGET_LENGTH])

    if (len(row['label_ids']) > MAX_TARGET_LENGTH and label_ids):
      label_ids[-1] = EOS_ID

    source_sequences.append(
        torch.tensor(
            source_ids,
            dtype=torch.long
        )
    )

    decoder_input_sequences.append(
        torch.tensor(
            decoder_input_ids,
            dtype=torch.long
        )
    )

    label_sequences.append(
        torch.tensor(
            label_ids,
            dtype=torch.long
        )
    )

  source_ids = pad_sequence(
      source_sequences,
      batch_first=True,
      padding_value=PAD_ID
  )

  decoder_input_ids = pad_sequence(
      decoder_input_sequences,
      batch_first=True,
      padding_value=PAD_ID
  )

  labels = pad_sequence(
      label_sequences,
      batch_first=True,
      padding_value=-100
  )

  return {
      'source_ids': source_ids,
      'decoder_input_ids': decoder_input_ids,
      'labels': labels
  }

loss_fn = torch.nn.CrossEntropyLoss(
        ignore_index = -100
    )

BATCH_SIZE = 4

train_loader = DataLoader(
    tokenized_dataset['train'],
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn
)

validation_loader = DataLoader(
    tokenized_dataset['validation'],
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn
)

test_loader = DataLoader(
    tokenized_dataset['test'],
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn
)


batch = next(iter(train_loader))

print(batch)


def create_padding_mask(token_ids, pad_id):
  return token_ids == pad_id

source_padding_mask = create_padding_mask(
    batch['source_ids'],
    PAD_ID
)

target_padding_mask = create_padding_mask(
    batch['decoder_input_ids'],
    PAD_ID
)

print(source_padding_mask)

print(target_padding_mask)

def create_casual_mask(sequence_length):
  return torch.triu(
      torch.ones(
          sequence_length,
          sequence_length,
          dtype=torch.bool
      ),
      diagonal=1
  )

print(batch['decoder_input_ids'].size())

target_length = batch['decoder_input_ids'].size(1)

print(target_length)

batch = next(iter(train_loader))

source_ids = batch['source_ids']
decoder_input_ids = batch['decoder_input_ids']
labels = batch['labels']

source_padding_mask = create_padding_mask(
    source_ids,
    PAD_ID
)

target_padding_mask = create_padding_mask(
    decoder_input_ids,
    PAD_ID
)

casual_mask = create_casual_mask(
    decoder_input_ids.size(1)
)


class TokenEmbedding(nn.Module):
  def __init__(self, vocab_size, embed_dim, pad_id):
    super().__init__()

    self.embed_dim = embed_dim

    self.embedding = nn.Embedding(
        num_embeddings=vocab_size,
        embedding_dim=embed_dim,
        padding_idx=pad_id
    )

  def forward(self, token_ids):
    embeddings = self.embedding(token_ids) * math.sqrt(self.embed_dim)

    return embeddings


VOCAB_SIZE = tokenizer.get_vocab_size()

print(VOCAB_SIZE)

EMBED_DIM = 512

token_embedding = TokenEmbedding(
    vocab_size=VOCAB_SIZE,
    embed_dim=EMBED_DIM,
    pad_id=PAD_ID
)

source_ids = batch['source_ids']
decoder_input_ids = batch['decoder_input_ids']


source_embeddings = token_embedding(source_ids)

decoder_embeddings = token_embedding(
    decoder_input_ids
)

print(source_embeddings)

print('Source IDs shape:')
print(source_ids.shape)

print('\nSource embeddings shape:')
print(source_embeddings.shape)

print('\nDecoder IDs shape:')
print(decoder_input_ids.shape)

print('\nDecoder embeddings shape:')
print(decoder_embeddings.shape)


class PositionalEncoding(nn.Module):
    def __init__(self, embed_dim, max_length=512, dropout=0.1):
        super().__init__()

        self.dropout = nn.Dropout(dropout)

        positions = torch.arange(
            max_length,
            dtype=torch.float
        ).unsqueeze(1)

        dimension_indices = torch.arange(
            0,
            embed_dim,
            2,
            dtype=torch.float
        )

        denominator = 10000 ** (dimension_indices / embed_dim)

        positional_encoding = torch.zeros(
            max_length,
            embed_dim
        )

        positional_encoding[:, 0::2] = torch.sin(
            positions / denominator
        )

        positional_encoding[:, 1::2] = torch.cos(
            positions / denominator
        )

        positional_encoding = positional_encoding.unsqueeze(0)

        self.register_buffer(
            "positional_encoding",
            positional_encoding
        )

    def forward(self, embeddings):
        sequence_length = embeddings.size(1)

        embeddings = embeddings + self.positional_encoding[:, :sequence_length]

        return self.dropout(embeddings)



positional_encoding = PositionalEncoding(
    embed_dim=EMBED_DIM,
    max_length=512,
    dropout=0.1
)

source_embeddings_with_position = positional_encoding(
    source_embeddings
)

decoder_embeddings_with_position = positional_encoding(
    decoder_embeddings
)


print(
    'Source embedding shape:',
    source_embeddings.shape
)

print(
    'Source + position shape:',
    source_embeddings_with_position.shape
)

print(
    'Decoder embedding shape:',
    decoder_embeddings.shape
)

print(
    'Decoder + position shape',
    decoder_embeddings_with_position.shape
)


class ScaledDotProductAttention (nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()

        self.dropout = nn.Dropout(dropout)
    def forward(self, query, key, value, mask=None):
       key_dim = query.size(-1)

       scores = query @ key.transpose(-2, -1) / math.sqrt(key_dim)

       if mask is not None:
           scores = scores.masked_fill(mask, float("-INF"))

       attention_weights = self.dropout(
           torch.softmax(scores, dim=-1)
       )

       context = attention_weights @ value

       return context, attention_weights


attention = ScaledDotProductAttention(
    dropout = 0.1
)


context, attention_weights = attention(
    query=source_embeddings_with_position,
    key=source_embeddings_with_position,
    value=source_embeddings_with_position,
)

source_attention_mask = (
    source_padding_mask.unsqueeze(1)
)

context, attention_weights = attention(
    query=source_embeddings_with_position,
    key=source_embeddings_with_position,
    value=source_embeddings_with_position,
    mask=source_attention_mask
)


print('Source attention mask shape:')
print(source_attention_mask.shape)

print('\nSource context shape:')
print(context.shape)

print('\nSource attention weights shape:')
print(attention_weights.shape)


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()

        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.head_dim = embed_dim // num_heads

        self.query_projection = nn.Linear(
            embed_dim,
            embed_dim
        )

        self.key_projection = nn.Linear(
            embed_dim,
            embed_dim
        )

        self.value_projection = nn.Linear(
            embed_dim,
            embed_dim
        )

        self.attention = ScaledDotProductAttention(dropout=dropout)

        self.output_projection = nn.Linear(
            embed_dim,
            embed_dim
        )

    def split_heads(self, x):
        batch_size, sequence_length, embed_dim = x.shape

        x = x.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim
        )

        x = x.transpose(1, 2)

        return x

    def combine_heads(self, x):
        batch_size, _, sequence_length, head_dim = x.shape

        x = x.transpose(1, 2)

        x = x.reshape(
            batch_size,
            sequence_length,
            self.embed_dim
        )

        return x

    def forward(self, query, key, value, attention_mask=None, key_padding_mask=None):
        query = self.query_projection(query)
        key = self.key_projection(key)
        value = self.value_projection(value)

        query = self.split_heads(query)
        key = self.split_heads(key)
        value = self.split_heads(value)

        combined_mask = None

        if attention_mask is not None:
            if attention_mask.dim() == 2:
                combined_mask = attention_mask.unsqueeze(1)
            elif attention_mask.dim() == 3:
                combined_mask = attention_mask.unsqueeze(2)
            else:
                combined_mask = attention_mask

        if key_padding_mask is not None:
            padding_mask = key_padding_mask[ :, None , None, :]

            if combined_mask is None:
                combined_mask = padding_mask
            else:
                combined_mask = (combined_mask | padding_mask)

        context, attention_weights = self.attention(
            query=query,
            key=key,
            value=value,
            mask=combined_mask
        )

        context = self.combine_heads(context)

        output = self.output_projection(context)

        return output, attention_weights

NUM_HEADS = 8

multi_head_attention = MultiHeadAttention(
    embed_dim=EMBED_DIM,
    num_heads=NUM_HEADS,
    dropout=0.1
)


mha_outputs, mha_weights = multi_head_attention (
    query=source_embeddings_with_position,
    key=source_embeddings_with_position,
    value=source_embeddings_with_position,
    key_padding_mask=source_padding_mask
)


print(mha_outputs.shape)

print(mha_weights.shape)



class FeedForward(nn.Module):
    def __init__(self, embed_dim, hidden_dim, dropout=0.1):
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
        )
    def forward(self,x):
        x = self.model(x)
        return x


hidden_dim = 2048
embed_dim = 512
model = FeedForward(
    embed_dim=embed_dim,
    hidden_dim=hidden_dim,
    dropout=0.1
)



model_out = model(source_embeddings_with_position)

print(model_out.shape)


class EncoderBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, hidden_dim, dropout=0.1):
        super().__init__()

        self.self_attention = MultiHeadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout
        )

        self.feed_forward = FeedForward(
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            dropout=dropout
        )

        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
    def forward(self, x, attention_mask=None, source_padding_mask=None):
        attention_output, attention_weights = self.self_attention(
            query=x,
            key=x,
            value=x,
            key_padding_mask=source_padding_mask
        )

        x = self.norm1(
            x + self.dropout1(attention_output)
        )

        feed_forward_output = self.feed_forward(x)

        x = self.norm2(
            x + self.dropout2(feed_forward_output)
        )

        return x, attention_weights


encoder_block = EncoderBlock(
    embed_dim=EMBED_DIM,
    num_heads=NUM_HEADS,
    hidden_dim=hidden_dim,
    dropout=0.1
)


encoder_input = positional_encoding(
    source_embeddings
)


encoder_output, encoder_attention_weights = encoder_block(
    x=encoder_input,
    source_padding_mask=source_padding_mask
)

print('Encoder input shape:')
print(encoder_input.shape)
print("-+-"*20)
print('\nEncoder output shape:')
print(encoder_output.shape)
print("-+-"*20)
print('\nEncoder attention weights shape:')
print(encoder_attention_weights.shape)
print("-+-"*20)


class Encoder (nn.Module):
    def __init__(self,
                 vocab_size,
                 embed_dim,
                 num_heads,
                 hidden_dim,
                 ff_hidden_dim,
                 num_layers,
                 max_len,
                 pad_id = 0,
                 dropout=0.1):
        super().__init__()
        self.token_embedding = TokenEmbedding(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            pad_id=pad_id
        )
        self.positional_encoding = PositionalEncoding(
            embed_dim=embed_dim,
            max_length=max_len,
            dropout = dropout
        )

        self.layers = nn.ModuleList([EncoderBlock (
            embed_dim=embed_dim,
            num_heads=num_heads,
            hidden_dim=hidden_dim,
            dropout=dropout
        )
        for _ in range(num_layers)
        ])

    def forward(self, source_ids, source_padding_mask=None):
        x = self.token_embedding(source_ids)
        x = self.positional_encoding(x)

        all_attention_weights = []

        for layer in self.layers:
            x, attention_weights = layer(
                x = x,
                source_padding_mask=source_padding_mask
            )
            all_attention_weights.append(attention_weights)

        return x, all_attention_weights



NUM_ENCODER_LAYERS = 6
MAX_LENGTH = 512

encoder = Encoder(
    vocab_size=VOCAB_SIZE,
    embed_dim=EMBED_DIM,
    num_heads=NUM_HEADS,
    hidden_dim=hidden_dim,
    ff_hidden_dim=hidden_dim,
    num_layers=NUM_ENCODER_LAYERS,
    max_len=MAX_LENGTH,
    pad_id=PAD_ID,
    dropout=0.1
)

class DecoderBlock(nn.Module):
    def __init__(self,
                 embed_dim,
                 num_heads,
                 ff_hidden_dim,
                 dropout=0.1
                 ):
        super().__init__()
        self.masked_self_attention = MultiHeadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout
        )
        self.cross_attention = MultiHeadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout
        )
        self.feed_forward = FeedForward(
            embed_dim=embed_dim,
            hidden_dim=ff_hidden_dim,
            dropout=dropout
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.norm3 = nn.LayerNorm(embed_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, x, encoder_output, target_padding_mask=None, causal_mask=None, source_padding_mask=None):
        self_attention_output, self_attention_weights = self.masked_self_attention(
            query=x,
            key=x,
            value=x,
            attention_mask=causal_mask,
            key_padding_mask=target_padding_mask
        )
        x = self.norm1(
            x + self.dropout1(self_attention_output)
        )
        cross_attention_output, cross_attention_weights = self.cross_attention(
            query=x,
            key=encoder_output,
            value=encoder_output,
            attention_mask=None,
            key_padding_mask=source_padding_mask
        )
        x = self.norm2(
            x + self.dropout2(cross_attention_output)
        )
        feed_forward_out = self.feed_forward(x)
        x = self.norm3(
            x + self.dropout3(feed_forward_out)
        )
        return x, self_attention_weights, cross_attention_weights



decoder_block = DecoderBlock(
    embed_dim=EMBED_DIM,
    num_heads=NUM_HEADS,
    ff_hidden_dim=hidden_dim,
    dropout=0.1
)

target_embeddings = token_embedding(
    decoder_input_ids

)


decoder_input = positional_encoding(
    target_embeddings
)


(decoder_out,
 decoder_self_attention_weights,
 decoder_cross_attention_weights
) = decoder_block(
    x=decoder_input,
    encoder_output=encoder_output,
    source_padding_mask=source_padding_mask
)

print(f"Decoder output shape: {decoder_out.shape}")



class Decoder(nn.Module):
    def __init__(self,
                            vocab_size,
                            embed_dim,
                            num_heads,
                            ff_hidden_dim,
                            num_layers,
                            max_len,
                            pad_id = 0,
                            dropout=0.1
                ):

        super().__init__()

        self.token_embedding = TokenEmbedding(
                vocab_size=vocab_size,
                embed_dim=embed_dim,
                pad_id=pad_id
            )

        self.positional_encoding = PositionalEncoding(
                embed_dim=embed_dim,
                max_length=max_len,
                dropout=dropout
            )
        self.layers = nn.ModuleList([DecoderBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    ff_hidden_dim=ff_hidden_dim,
                    dropout=dropout

                )
        for _ in range(num_layers)
        ])


    def forward(self, tgt_ids, encoder_output, target_padding_mask=None,
                causal_mask=None, source_padding_mask=None):
        x = self.token_embedding(tgt_ids)
        x = self.positional_encoding(x)
        all_self_attention_weights = []
        all_cross_attention_weights = []
        for layer in self.layers:
            x, self_attention_weights, cross_attention_weights = layer(
                x=x,
                encoder_output=encoder_output,
                target_padding_mask=target_padding_mask,
                causal_mask=causal_mask,
                source_padding_mask=source_padding_mask,
            )
            all_self_attention_weights.append(self_attention_weights)
            all_cross_attention_weights.append(cross_attention_weights)
        return x, all_self_attention_weights, all_cross_attention_weights


NUM_DECODER_LAYERS = 6
decoder = Decoder(
    vocab_size=VOCAB_SIZE,
    embed_dim=EMBED_DIM,
    num_heads=NUM_HEADS,
    ff_hidden_dim=hidden_dim,
    num_layers=NUM_DECODER_LAYERS,
    max_len=MAX_LENGTH,
    pad_id=PAD_ID,
    dropout=0.1
)


decoder_out, decoder_self_attention_weights, decoder_cross_attention_weights = decoder(
    decoder_input_ids,
    source_padding_mask=source_padding_mask,
    encoder_output=encoder_output
)
print(f"decoder_out: {decoder_out.shape}")
print(f"decoder_self_attention_weights: {decoder_self_attention_weights[0].shape}")
print(f"decoder_cross_attention_weights: {decoder_cross_attention_weights[0].shape}")



decoder_out, decoder_self_attention_weights, decoder_cross_attention_weights = decoder(
    decoder_input_ids,
    source_padding_mask=source_padding_mask,
    encoder_output=encoder_output
)
print(f"decoder_out: {decoder_out.shape}")
print(f"decoder_self_attention_weights: {decoder_self_attention_weights[0].shape}")
print(f"decoder_cross_attention_weights: {decoder_cross_attention_weights[0].shape}")

class Transformer(nn.Module):
    def __init__(
            self,
            src_vocab_size,
            tgt_vocab_size,
            src_pad_id,
            tgt_pad_id,
            embed_dim,
            num_heads,
            ff_hidden_dim,
            num_layers,
            dropout=0.1
    ):
        super().__init__()

        self.encoder = Encoder(
            vocab_size=src_vocab_size,
            embed_dim=embed_dim,
            num_heads=num_heads,
            hidden_dim=hidden_dim,
            ff_hidden_dim=ff_hidden_dim,
            num_layers=num_layers,
            max_len=MAX_LENGTH,
            pad_id=src_pad_id,
            dropout=dropout
        )

        self.decoder = Decoder(
            vocab_size=tgt_vocab_size,
            embed_dim=embed_dim,
            num_heads=num_heads,
            ff_hidden_dim=ff_hidden_dim,
            num_layers=num_layers,
            max_len=MAX_LENGTH,
            pad_id=tgt_pad_id,
            dropout=dropout
        )
        self.linear = nn.Linear(embed_dim, tgt_vocab_size)

        # self.softmax = nn.Softmax(dim=-1)

    def forward(self, src_input_ids, tgt_input_ids, source_padding_mask=None,
                target_padding_mask=None, causal_mask=None):
        encoder_output, encoder_attention_weights = self.encoder(
            source_ids=src_input_ids,
            source_padding_mask=source_padding_mask
        )
        decoder_output, decoder_self_attention_weights, decoder_cross_attention_weights = self.decoder(
            tgt_ids=tgt_input_ids,
            encoder_output=encoder_output,
            target_padding_mask=target_padding_mask,
            causal_mask=causal_mask,
            source_padding_mask=source_padding_mask,
        )
        logits = self.linear(decoder_output)
        return logits, encoder_attention_weights, decoder_self_attention_weights, decoder_cross_attention_weights



transformer = Transformer(
            src_vocab_size = VOCAB_SIZE,
            tgt_vocab_size =VOCAB_SIZE,
            src_pad_id = PAD_ID,
            tgt_pad_id = PAD_ID,
            embed_dim = EMBED_DIM,
            num_heads = NUM_HEADS,
            ff_hidden_dim = hidden_dim,
            num_layers = NUM_ENCODER_LAYERS,
            dropout=0.1
)



logits,encoder_attention_weights, decoder_self_attention_weights, decoder_cross_attention_weights= transformer(
    src_input_ids=source_ids,
    tgt_input_ids=decoder_input_ids,
    source_padding_mask=source_padding_mask
)

print(f"logits: {logits.shape}")
print(f"encoder_attention_weights: {encoder_attention_weights[0].shape}")
print(f"decoder_self_attention_weights: {decoder_self_attention_weights[0].shape}")
print(f"decoder_cross_attention_weights: {decoder_cross_attention_weights[0].shape}")






import torch
from tqdm.auto import tqdm


def get_noam_lr(step, embed_dim, warmup_steps, factor=1.0):
    if step == 0:
        step = 1
    return factor * (
        (embed_dim ** -0.5) * min(step ** -0.5, step * (warmup_steps ** -1.5))
    )


def train_one_epoch(
    model,
    data_loader,
    optimizer,
    loss_fn,
    device,
    vocab_size,
    embed_dim,
    warmup_steps,
    global_step
):
    model.train()

    total_loss = 0.0
    total_valid_tokens = 0

    progress_bar = tqdm(
        data_loader,
        desc="Training",
        leave=False
    )

    for batch in progress_bar:

        source_ids = batch["source_ids"].to(device)
        decoder_input_ids = batch["decoder_input_ids"].to(device)
        labels = batch["labels"].to(device)

        source_padding_mask = batch.get("source_padding_mask")
        target_padding_mask = batch.get("target_padding_mask")
        causal_mask = batch.get("causal_mask")

        if source_padding_mask is not None:
            source_padding_mask = source_padding_mask.to(device)
        if target_padding_mask is not None:
            target_padding_mask = target_padding_mask.to(device)
        if causal_mask is not None:
            causal_mask = causal_mask.to(device)

        optimizer.zero_grad(set_to_none=True)

        logits, _, _, _ = model(
            src_input_ids=source_ids,
            tgt_input_ids=decoder_input_ids,
            source_padding_mask=source_padding_mask,
            target_padding_mask=target_padding_mask,
            causal_mask=causal_mask
        )

        loss = loss_fn(
            logits.reshape(-1, vocab_size),
            labels.reshape(-1)
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        global_step += 1

        current_lr = get_noam_lr(
            step=global_step,
            embed_dim=embed_dim,
            warmup_steps=warmup_steps,
            factor=0.2
        )

        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr

        optimizer.step()

        valid_tokens = (
            labels != -100
        ).sum().item()

        total_loss += loss.item() * valid_tokens
        total_valid_tokens += valid_tokens

        progress_bar.set_postfix(
            loss=f"{loss.item():.4f}",
            lr=f"{current_lr:.6f}"
        )

    average_loss = total_loss / total_valid_tokens

    return average_loss, global_step


def evaluate(
    model,
    data_loader,
    loss_fn,
    device,
    vocab_size
):
    model.eval()

    total_loss = 0.0
    total_valid_tokens = 0

    with torch.no_grad():

        for batch in data_loader:

            source_ids = batch["source_ids"].to(device)
            decoder_input_ids = batch["decoder_input_ids"].to(device)
            labels = batch["labels"].to(device)

            source_padding_mask = batch.get("source_padding_mask")
            target_padding_mask = batch.get("target_padding_mask")
            causal_mask = batch.get("causal_mask")

            if source_padding_mask is not None:
                source_padding_mask = source_padding_mask.to(device)
            if target_padding_mask is not None:
                target_padding_mask = target_padding_mask.to(device)
            if causal_mask is not None:
                causal_mask = causal_mask.to(device)

            logits, _, _, _ = model(
                src_input_ids=source_ids,
                tgt_input_ids=decoder_input_ids,
                source_padding_mask=source_padding_mask,
                target_padding_mask=target_padding_mask,
                causal_mask=causal_mask
            )

            loss = loss_fn(
                logits.reshape(-1, vocab_size),
                labels.reshape(-1)
            )

            valid_tokens = (
                labels != -100
            ).sum().item()

            total_loss += loss.item() * valid_tokens
            total_valid_tokens += valid_tokens

    average_loss = (
        total_loss / total_valid_tokens
    )

    return average_loss


def train_model(
    model,
    train_loader,
    validation_loader,
    optimizer,
    loss_fn,
    device,
    vocab_size,
    embed_dim,
    warmup_steps,
    num_epochs
):
    train_losses = []
    validation_losses = []

    best_validation_loss = float("inf")
    global_step = 0

    for epoch in range(1, num_epochs + 1):

        train_loss, global_step = train_one_epoch(
            model=model,
            data_loader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            warmup_steps=warmup_steps,
            global_step=global_step
        )

        validation_loss = evaluate(
            model=model,
            data_loader=validation_loader,
            loss_fn=loss_fn,
            device=device,
            vocab_size=vocab_size
        )

        train_losses.append(train_loss)
        validation_losses.append(validation_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch:02d}/{num_epochs} | "
            f"Step: {global_step} | "
            f"LR: {current_lr:.6f} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Validation Loss: {validation_loss:.4f}"
        )

        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "global_step": global_step,
                    "validation_loss": validation_loss,
                },
                "best_transformer_model.pt"
            )

            print("Best model saved.")

    return train_losses, validation_losses




optimiser = torch.optim.Adam(
    transformer.parameters(),
    lr=0.0001,
    betas=(0.9, 0.98),
    eps=1e-9
)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = transformer.to(device)

source_ids = source_ids.to(device)
decoder_input_ids = decoder_input_ids.to(device)
labels = labels.to(device)

if source_padding_mask is not None:
    source_padding_mask = source_padding_mask.to(device)
if target_padding_mask is not None:
    target_padding_mask = target_padding_mask.to(device)
if casual_mask is not None:
    casual_mask = casual_mask.to(device)

logits, _, _, _ = model(
    src_input_ids=source_ids,
    tgt_input_ids=decoder_input_ids,
    source_padding_mask=source_padding_mask
)
logits = logits.to(device)

loss_fn = nn.CrossEntropyLoss(
    ignore_index=-100,
    label_smoothing=0.1
)

loss = loss_fn(
    logits.reshape(-1, VOCAB_SIZE),
    labels.reshape(-1)
)

NUM_EPOCHS = 3
WARMUP_STEPS = NUM_EPOCHS * len(train_loader)

def get_noam_lr(step, embed_dim, warmup_steps, factor=1.0):
    if step == 0:
        step = 1
    return factor * (
        (embed_dim ** -0.5) * min(step ** -0.5, step * (warmup_steps ** -1.5))
    )



train_losses, validation_losses = train_model(
    model=model,
    train_loader=train_loader,
    validation_loader=validation_loader,
    optimizer=optimiser,
    loss_fn=loss_fn,
    device=device,
    vocab_size=VOCAB_SIZE,
    embed_dim=EMBED_DIM,
    warmup_steps=WARMUP_STEPS,
    num_epochs=NUM_EPOCHS
)
