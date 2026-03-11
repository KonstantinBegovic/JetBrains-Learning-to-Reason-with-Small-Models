from datasets import load_dataset
from collections import Counter
import numpy as np
import gc
import re

def subsample(sentence_idx, t=1e-5):
    sentence_idx = np.array(sentence_idx)

    freqs = word_freqs[sentence_idx]
    mask = freqs > 0

    sentence_idx = sentence_idx[mask]
    freqs = freqs[mask]

    p_keep = np.sqrt(t / freqs) + (t / freqs)
    rand = np.random.rand(len(sentence_idx))

    return sentence_idx[rand < p_keep].tolist()


def sigmoid(x):
    x = np.clip(x, -10, 10)
    return 1 / (1 + np.exp(-x))


def forward(batch_sentences, mask):
    input_val = W_in[batch_sentences]

    mask_sum = mask.sum(axis=1, keepdims=True)
    mask_sum[mask_sum == 0] = 1

    v_avg = (input_val * mask[..., None]).sum(axis=1) / mask_sum
    return v_avg


def negative_sampling_step(v_avg, targets, batch_sentences, mask, K=10):
    B, D = v_avg.shape

    dW_in = np.zeros_like(W_in)
    dW_out = np.zeros_like(W_out)

    loss = 0.0

    for i in range(B):

        context_vec = v_avg[i]
        target = targets[i]

        u_pos = W_out[target]

        score_pos = np.dot(context_vec, u_pos)
        sig_pos = sigmoid(score_pos)

        loss += -np.log(sig_pos + 1e-9)

        grad_pos = sig_pos - 1

        dW_out[target] += grad_pos * context_vec
        d_context = grad_pos * u_pos

        neg_samples = np.random.choice(vocab_size, size=K, p=unigram_dist)

        u_neg = W_out[neg_samples]

        scores_neg = u_neg @ context_vec
        sig_neg = sigmoid(scores_neg)

        loss += -np.sum(np.log(1 - sig_neg + 1e-9))

        grad_neg = sig_neg

        dW_out[neg_samples] += grad_neg[:, None] * context_vec
        d_context += (grad_neg[:, None] * u_neg).sum(axis=0)

        valid_indices = batch_sentences[i][mask[i] == 1]

        if len(valid_indices) > 0:
            dW_in[valid_indices] += d_context / len(valid_indices)

    return loss / B, dW_in, dW_out

def most_similar(word, top_k=10):
    idx = word_to_index.get(word)
    if idx is None:
        return []

    query_vec = embeddings_norm[idx]

    sims = embeddings_norm @ query_vec

    sims[idx] = -1

    top_indices = np.argsort(-sims)[:top_k]

    return [(index_to_word[i], sims[i]) for i in top_indices]

if __name__ == '__main__':

    dataset = []
    for record in load_dataset("wikitext", "wikitext-2-raw-v1", split="train"):
        line = record["text"]

        words = []
        for token in line.split():
            token = re.sub(r'[^a-zA-Z0-9]', '', token)

            if token and token.isascii():
                words.append(token.lower())

        if len(words) > 5:
            dataset.append(words)

    dataset = np.array(dataset, dtype=object)

    vocab = [rec for recenica in dataset for rec in recenica]
    word_counts = Counter(vocab)
    vocab_size = 10000+2
    most_common = word_counts.most_common(vocab_size-1)

    vocab = [rec for rec, _ in most_common]
    vocab.append('<UNK>')
    vocab.append('<PAD>')
    word_to_index = {rec: i for i, rec in enumerate(vocab)}
    index_to_word = {i: rec for i, rec in enumerate(vocab)}

    UNK_IDX = vocab_size-2
    PAD_IDX = vocab_size-1

    embedding_dim = 64
    W_in = np.random.randn(vocab_size, embedding_dim) * 0.01
    W_out = np.random.randn(vocab_size, embedding_dim) * 0.01
    word_to_index.get('banana', '<UNK>')

    all_tokens = []
    for sentence in dataset:
        for word in sentence:
            all_tokens.append(word_to_index.get(word, word_to_index['<UNK>']))

    word_counts = np.bincount(all_tokens, minlength=vocab_size).astype(np.float64)

    unigram_dist = word_counts ** 0.75
    unigram_dist /= unigram_dist.sum()

    total_count = word_counts.sum()
    word_freqs = word_counts / total_count

    lr = 0.007
    batch_size = 128
    epochs = 30
    window = 5

    np.random.seed(7)
    num_sentences = len(dataset)
    steps_per_epoch = max(1, num_sentences // batch_size)

    for epoch in range(epochs):
        perm = np.random.permutation(num_sentences)
        epoch_loss = 0
        total_batches = 0

        for step in range(steps_per_epoch):
            batch_indices = perm[step * batch_size:(step + 1) * batch_size]
            batch_sentences = []
            batch_centers = []

            for idx in batch_indices:
                sentence = dataset[idx]
                sentence_idx = [word_to_index.get(w, word_to_index['<UNK>']) for w in sentence]

                sentence_idx = subsample(sentence_idx)

                if len(sentence_idx) < 2:
                    continue

                for t in range(len(sentence_idx)):

                    center = sentence_idx[t]

                    left = max(0, t - window)
                    right = min(len(sentence_idx), t + window + 1)

                    context = sentence_idx[left:t] + sentence_idx[t+1:right]

                    if len(context) == 0:
                        continue

                    batch_sentences.append(context)
                    batch_centers.append(center)

            if len(batch_sentences) == 0:
                continue

            max_len = max(len(s) for s in batch_sentences)

            batch_array = np.array([
                s + [PAD_IDX] * (max_len - len(s))
                for s in batch_sentences
            ])

            mask = (batch_array != PAD_IDX).astype(np.float32)
            v_avg = forward(batch_array, mask)
            loss, dW_in, dW_out = negative_sampling_step(
                v_avg,
                np.array(batch_centers),
                batch_array,
                mask,
                K=10
            )

            W_in -= lr * dW_in
            W_out -= lr * dW_out

            epoch_loss += loss
            total_batches += 1

        avg_loss = epoch_loss / max(total_batches, 1)

        print(f"Epoch {epoch}: loss = {avg_loss:.4f}")

    embeddings = W_in + W_out
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9
    embeddings_norm = embeddings / norms

    print("wine:", most_similar("wine"))
    print("trust:", most_similar("trust"))
    print("sound:", most_similar("track"))


'''
OUTPUT:

Epoch 0: loss = 7.2359
Epoch 1: loss = 4.8120
Epoch 2: loss = 3.6866
Epoch 3: loss = 3.4109
Epoch 4: loss = 3.3216
Epoch 5: loss = 3.2829
Epoch 6: loss = 3.2642
Epoch 7: loss = 3.2537
Epoch 8: loss = 3.2462
Epoch 9: loss = 3.2419
Epoch 10: loss = 3.2376
Epoch 11: loss = 3.2343
Epoch 12: loss = 3.2326
Epoch 13: loss = 3.2309
Epoch 14: loss = 3.2298
Epoch 15: loss = 3.2289
Epoch 16: loss = 3.2272
Epoch 17: loss = 3.2265
Epoch 18: loss = 3.2248
Epoch 19: loss = 3.2254
Epoch 20: loss = 3.2239
Epoch 21: loss = 3.2240
Epoch 22: loss = 3.2235
Epoch 23: loss = 3.2227
Epoch 24: loss = 3.2231
Epoch 25: loss = 3.2212
Epoch 26: loss = 3.2204
Epoch 27: loss = 3.2214
Epoch 28: loss = 3.2197
Epoch 29: loss = 3.2184
wine: [('du', np.float64(0.8433362691336075)), ('commissioner', np.float64(0.8343699756636822)), ('1890', np.float64(0.8310552400496606)), ('gardens', np.float64(0.8302844950695581)), ('borders', np.float64(0.8262230907967629)), ('herzegovina', np.float64(0.8226521428502531)), ('executed', np.float64(0.8188715180552154)), ('symbol', np.float64(0.8181823598884848)), ('restricted', np.float64(0.8166518490217136)), 
('jr', np.float64(0.8121017831054547))]
trust: [('supporters', np.float64(0.8049740797446482)), ('sporting', np.float64(0.7978851496354769)), ('visits', np.float64(0.7948255850718288)), ('fund', np.float64(0.790588109881301)), ('tenure', np.float64(0.7878792835859563)), ('singh', np.float64(0.7820194910365811)), ('ian', np.float64(0.7808870100815686)), ('jr', np.float64(0.7665189586772527)), ('restrictions', np.float64(0.762269642939041)), ('sponsored', np.float64(0.7622580081232389))]
sound: [('release', np.float64(0.8718521933212888)), ('set', np.float64(0.866808775751297)), ('one', np.float64(0.8643221341935523)), ('single', np.float64(0.8600003865805281)), ('carey', np.float64(0.8592567969643584)), ('list', np.float64(0.8591098653061359)), ('all', np.float64(0.8562429056711597)), ('top', np.float64(0.8552112560584212)), ('previous', np.float64(0.8545312762651561)), ('aerosmith', np.float64(0.8542003883891378))]

'''
