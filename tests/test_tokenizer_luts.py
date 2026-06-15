"""Tests for the byte-length LUT logic, using a fake SentencePiece processor.

These pin the boundary cases that the +1 byte-accounting bug got wrong, without
needing the sentencepiece package installed.
"""

from __future__ import annotations

from pgolf.tokenizer.bpe import SPACE_META, build_byte_length_luts


class FakeSP:
    """Minimal stand-in for SentencePieceProcessor for LUT tests.

    Pieces is an ordered list; index is the token id. Control/unknown/unused and
    byte tokens are flagged by id sets.
    """

    def __init__(self, pieces, control=(), unknown=(), unused=(), byte=()):
        self._pieces = list(pieces)
        self._control = set(control)
        self._unknown = set(unknown)
        self._unused = set(unused)
        self._byte = set(byte)

    def vocab_size(self):
        return len(self._pieces)

    def id_to_piece(self, i):
        return self._pieces[i]

    def piece_to_id(self, piece):
        return self._pieces.index(piece) if piece in self._pieces else self.unk_id()

    def unk_id(self):
        return next(iter(self._unknown), -1)

    def is_control(self, i):
        return i in self._control

    def is_unknown(self, i):
        return i in self._unknown

    def is_unused(self, i):
        return i in self._unused

    def is_byte(self, i):
        return i in self._byte


def test_leading_space_counts_one_byte_not_three() -> None:
    # "▁the" decodes to " the": 1 space byte + 3 letter bytes = 4.
    sp = FakeSP(
        pieces=["<unk>", "<s>", "</s>", SPACE_META, SPACE_META + "the", "the"],
        control=(1, 2),
        unknown=(0,),
    )
    luts = build_byte_length_luts(sp)
    space_the_id = 4
    bare_the_id = 5
    assert luts["base_bytes"][space_the_id] == 4  # not 6 (the meta symbol is 3 bytes on disk)
    assert luts["has_leading_space"][space_the_id] is True
    assert luts["base_bytes"][bare_the_id] == 3
    assert luts["has_leading_space"][bare_the_id] is False


def test_no_off_by_one_on_plain_piece() -> None:
    sp = FakeSP(
        pieces=["<unk>", "<s>", "</s>", SPACE_META, "ing"],
        control=(1, 2),
        unknown=(0,),
    )
    luts = build_byte_length_luts(sp)
    assert luts["base_bytes"][4] == 3  # "ing", exactly three bytes, no +1


def test_byte_fallback_token_is_one_byte() -> None:
    sp = FakeSP(
        pieces=["<unk>", "<s>", "</s>", SPACE_META, "<0xFF>"],
        control=(1, 2),
        unknown=(0,),
        byte=(4,),
    )
    luts = build_byte_length_luts(sp)
    assert luts["base_bytes"][4] == 1


def test_special_tokens_flagged_boundary_and_zero_bytes() -> None:
    sp = FakeSP(
        pieces=["<unk>", "<s>", "</s>", SPACE_META, "word"],
        control=(1, 2),
        unknown=(0,),
    )
    luts = build_byte_length_luts(sp)
    for special in (0, 1, 2):
        assert luts["is_boundary_token"][special] is True
        assert luts["base_bytes"][special] == 0
    assert luts["is_boundary_token"][4] is False


def test_multibyte_utf8_counted_in_bytes_not_chars() -> None:
    # "café" is 5 UTF-8 bytes (é is 2). With a leading space it is 6.
    sp = FakeSP(
        pieces=["<unk>", "<s>", "</s>", SPACE_META, SPACE_META + "café"],
        control=(1, 2),
        unknown=(0,),
    )
    luts = build_byte_length_luts(sp)
    assert luts["base_bytes"][4] == 6
