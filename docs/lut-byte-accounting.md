# Byte accounting in the BPB lookup table

The track scores bits per byte, not bits per token:

```
val_bpb = (cross_entropy_nats / ln(2)) * (token_count / byte_count)
```

A model predicts tokens, so the cross-entropy is per token. To report BPB you
multiply by `token_count / byte_count`, and that needs a byte count for the
validation split. The byte count is a sum over a per-token lookup table: for
each predicted token, how many UTF-8 bytes does it stand for?

Get that table wrong and the reported BPB is wrong in a way that does not show
up as a crash. It shows up as a number that looks competitive and then fails to
reproduce on anyone else's box. This exact failure recurred across several
public submissions as an off-by-one: an extra `+ 1` byte per token, which lowers
the reported BPB by a flattering and entirely fictional amount.

## The three cases

`build_byte_length_luts` in `pgolf.tokenizer.bpe` handles each token id:

**Normal subword pieces.** Count the UTF-8 byte length of the piece text. A
SentencePiece BPE model marks a leading space with the meta symbol `U+2581`
(`▁`). That symbol is three bytes on disk but represents a single space, so strip
it and add exactly one byte for the space it stands for. The piece `▁the`
decodes to ` the`: one space byte plus three letter bytes, four bytes total, not
six. There is no other `+1` anywhere. The only extra byte is the leading space.

**Byte-fallback tokens.** When `byte_fallback` is on, rare characters decompose
into single-byte tokens like `<0xFF>`. Each contributes exactly one byte.

**Special tokens.** Control, unknown, and unused ids (the `<s>`, `</s>`, `<unk>`
of the vocabulary) contribute zero bytes and are flagged as boundary tokens, so
the scorer can skip them.

## Why a test pins it

The bug is invisible at runtime and costs you the submission, so the boundary
cases are pinned in `tests/test_tokenizer_luts.py` with a fake SentencePiece
processor (no model file or dependency needed):

- a leading-space piece counts the space as one byte, not the meta symbol's
  three,
- a plain piece has no `+1`,
- a byte-fallback token is one byte,
- a multibyte character is counted in bytes, not characters (`café` is five
  bytes because `é` is two),
- special tokens are zero bytes and flagged as boundaries.

If a refactor reintroduces the off-by-one, one of these fails immediately rather
than weeks later when a reviewer cannot reproduce the score.
