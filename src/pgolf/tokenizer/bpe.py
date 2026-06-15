"""Train a SentencePiece BPE tokenizer and build its byte-length LUTs.

Why these LUTs matter. The track scores in bits per byte (BPB), not bits per
token, so converting a per-token cross-entropy into BPB requires knowing how
many UTF-8 bytes each token stands for:

    val_bpb = (cross_entropy_nats / ln(2)) * (token_count / byte_count)

The byte count comes from a lookup table indexed by token id. Getting that
table right is the whole ballgame: an off-by-one here (counting one extra byte
per token, a bug that recurred across several public submissions) silently
lowers the reported BPB and produces a number that does not reproduce. This
module builds the table the careful way and ships a test that pins the boundary
cases.

SentencePiece marks a leading space with the meta symbol ``U+2581`` ("lower one
eighth block", written ``▁``). That symbol is one UTF-8 byte's worth of meaning
(a single space) but three bytes on disk, so it must be stripped and replaced by
a single space byte before counting. Byte-fallback tokens count as exactly one
byte. Control, unknown, and unused tokens contribute nothing.

The heavy ``sentencepiece`` dependency is imported lazily inside
:func:`train_bpe_tokenizer`, so :func:`build_byte_length_luts` and the rest of
the pipeline import cleanly on a machine that only needs to read an existing
model.
"""

from __future__ import annotations

from dataclasses import dataclass

# SentencePiece's leading-space meta symbol (U+2581). One space byte of meaning.
SPACE_META = "▁"


@dataclass(frozen=True)
class TokenizerSpec:
    """Parameters for one BPE tokenizer build."""

    name: str = "fineweb_8192_bpe"
    vocab_size: int = 8192
    model_type: str = "bpe"
    character_coverage: float = 0.9995
    byte_fallback: bool = True
    # Keep the leading-space symbol as its own token; the LUT math relies on it.
    user_defined_symbols: tuple[str, ...] = ()
    input_sentence_size: int = 2_000_000  # subsample huge corpora for training speed
    shuffle_input_sentence: bool = True


def train_bpe_tokenizer(
    corpus_path: str,
    output_prefix: str,
    spec: TokenizerSpec | None = None,
) -> str:
    """Train a SentencePiece BPE model from a plain-text corpus.

    ``corpus_path`` is one document per line. Returns the path to the written
    ``.model`` file. Requires the ``sentencepiece`` package.
    """
    spec = spec or TokenizerSpec()
    try:
        import sentencepiece as spm
    except ImportError as e:  # pragma: no cover - exercised only without the dep
        raise ImportError(
            "training a tokenizer needs the 'sentencepiece' package: pip install sentencepiece"
        ) from e

    spm.SentencePieceTrainer.train(
        input=corpus_path,
        model_prefix=output_prefix,
        vocab_size=spec.vocab_size,
        model_type=spec.model_type,
        character_coverage=spec.character_coverage,
        byte_fallback=spec.byte_fallback,
        user_defined_symbols=list(spec.user_defined_symbols),
        input_sentence_size=spec.input_sentence_size,
        shuffle_input_sentence=spec.shuffle_input_sentence,
        # Reserve fixed ids so downstream code can hardcode them.
        unk_id=0,
        bos_id=1,
        eos_id=2,
        pad_id=-1,
    )
    return f"{output_prefix}.model"


def _piece_byte_length(piece: str) -> tuple[int, bool]:
    """Bytes a normal subword piece represents, and whether it leads with a space.

    A leading ``▁`` is replaced by a single space byte, matching how the piece
    renders in decoded text.
    """
    has_leading_space = piece.startswith(SPACE_META)
    if has_leading_space:
        piece = piece[len(SPACE_META):]
    n_bytes = len(piece.encode("utf-8"))
    if has_leading_space:
        n_bytes += 1  # the leading space is one byte
    return n_bytes, has_leading_space


def build_byte_length_luts(sp) -> dict[str, list]:
    """Build byte-length lookup tables from a loaded SentencePieceProcessor.

    Returns a dict with three lists indexed by token id:

      base_bytes        UTF-8 byte length each token contributes
      has_leading_space whether the token begins a new space-delimited word
      is_boundary_token whether the id is a special (control/unknown/unused) token

    There is deliberately no ``+ 1`` on the byte count of normal pieces: the only
    extra byte is the leading space, added inside ``_piece_byte_length``.
    """
    assert sp.piece_to_id(SPACE_META) != sp.unk_id(), (
        "tokenizer must keep the leading-space symbol as its own token for correct BPB"
    )
    n = int(sp.vocab_size())
    base_bytes: list[int] = [0] * n
    has_leading_space: list[bool] = [False] * n
    is_boundary_token: list[bool] = [True] * n

    for token_id in range(n):
        if sp.is_control(token_id) or sp.is_unknown(token_id) or sp.is_unused(token_id):
            continue
        is_boundary_token[token_id] = False
        if sp.is_byte(token_id):
            base_bytes[token_id] = 1
            continue
        piece = sp.id_to_piece(token_id)
        n_bytes, leading = _piece_byte_length(piece)
        base_bytes[token_id] = n_bytes
        has_leading_space[token_id] = leading

    return {
        "base_bytes": base_bytes,
        "has_leading_space": has_leading_space,
        "is_boundary_token": is_boundary_token,
    }
