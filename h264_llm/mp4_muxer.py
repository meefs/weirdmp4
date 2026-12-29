"""Pure-Python ISO BMFF (MP4) muxer for H.264 VFR compute streams."""

import struct
from typing import List, Tuple


def _box(tag: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", 8 + len(payload)) + tag + payload


def _full_box(tag: bytes, version: int, flags: int, payload: bytes) -> bytes:
    hdr = struct.pack(">I", (version << 24) | (flags & 0xFFFFFF))
    return _box(tag, hdr + payload)


def _encode_avcc(sps: bytes, pps: bytes) -> bytes:
    """Build AVCDecoderConfigurationRecord (avcC) from raw SPS and PPS NALUs."""
    profile_idc = sps[1]
    profile_compat = sps[2]
    level_idc = sps[3]
    out = bytearray([
        1,              # configurationVersion
        profile_idc,
        profile_compat,
        level_idc,
        0xFF,           # lengthSizeMinusOne = 3 (4-byte NAL length)
        0xE1,           # numOfSequenceParameterSets = 1
    ])
    out.extend(struct.pack(">H", len(sps)))
    out.extend(sps)
    out.append(1)       # numOfPictureParameterSets = 1
    out.extend(struct.pack(">H", len(pps)))
    out.extend(pps)
    return bytes(out)


def write_mp4(
    out_path: str,
    sps: bytes,
    pps: bytes,
    frames: List[bytes],
    durations: List[int],
    width: int = 2048,
    height: int = 512,
    timescale: int = 100000,
) -> None:
    """Write a standard MP4 file containing AVCC-framed H.264 NALUs and VFR stts."""
    assert len(frames) == len(durations) and len(frames) > 0

    # Pack AVCC packets into mdat
    mdat_body = bytearray()
    sample_sizes: List[int] = []
    for nal in frames:
        pkt = struct.pack(">I", len(nal)) + nal
        mdat_body.extend(pkt)
        sample_sizes.append(len(pkt))

    # Build stts (run-length encoded durations)
    stts_runs: List[Tuple[int, int]] = []
    for d in durations:
        if stts_runs and stts_runs[-1][1] == d:
            stts_runs[-1] = (stts_runs[-1][0] + 1, d)
        else:
            stts_runs.append((1, d))

    total_duration = sum(durations)
    ftyp = _box(b"ftyp", b"isom" + struct.pack(">I", 512) + b"isomiso2avc1mp41")

    # Compute chunk offset after mdat header; build moov first or mdat first.
    # Putting mdat right after ftyp makes chunk_offset fixed and simple!
    mdat = _box(b"mdat", bytes(mdat_body))
    chunk_offset = len(ftyp) + 8

    # mvhd (movie header, version 0)
    mvhd_payload = (
        struct.pack(">IIII", 0, 0, timescale, total_duration)
        + struct.pack(">IH", 0x00010000, 0x0100)
        + b"\x00" * 10
        + struct.pack(">9I", 0x00010000, 0, 0, 0, 0x00010000, 0, 0, 0, 0x40000000)
        + b"\x00" * 24
        + struct.pack(">I", 2)  # next_track_ID
    )
    mvhd = _full_box(b"mvhd", 0, 0, mvhd_payload)

    # tkhd
    tkhd_payload = (
        struct.pack(">IIIII", 0, 0, 1, 0, total_duration)
        + b"\x00" * 8
        + struct.pack(">HHHH", 0, 0, 0, 0)
        + struct.pack(">9I", 0x00010000, 0, 0, 0, 0x00010000, 0, 0, 0, 0x40000000)
        + struct.pack(">II", width << 16, height << 16)
    )
    tkhd = _full_box(b"tkhd", 0, 3, tkhd_payload)  # flags=3 (enabled + in_movie)

    # mdhd
    mdhd_payload = struct.pack(">IIIIHH", 0, 0, timescale, total_duration, 0x55C4, 0)
    mdhd = _full_box(b"mdhd", 0, 0, mdhd_payload)

    # hdlr
    hdlr_payload = struct.pack(">II", 0, 0) + b"vide" + b"\x00" * 12 + b"VideoHandler\x00"
    hdlr = _full_box(b"hdlr", 0, 0, hdlr_payload)

    # vmhd
    vmhd = _full_box(b"vmhd", 0, 1, struct.pack(">HHHH", 0, 0, 0, 0))

    # dinf -> dref -> url
    url = _full_box(b"url ", 0, 1, b"")
    dref = _full_box(b"dref", 0, 0, struct.pack(">I", 1) + url)
    dinf = _box(b"dinf", dref)

    # stsd -> avc1 -> avcC
    avcc = _box(b"avcC", _encode_avcc(sps, pps))
    compressor = b"\x00" * 32
    avc1_payload = (
        b"\x00" * 6
        + struct.pack(">H", 1)        # data_reference_index
        + b"\x00" * 16
        + struct.pack(">HHII", width, height, 0x00480000, 0x00480000)
        + b"\x00" * 4
        + struct.pack(">H", 1)        # frame_count
        + compressor
        + struct.pack(">Hh", 24, -1)  # depth, pre_defined
        + avcc
    )
    avc1 = _box(b"avc1", avc1_payload)
    stsd = _full_box(b"stsd", 0, 0, struct.pack(">I", 1) + avc1)

    # stts
    stts_body = bytearray(struct.pack(">I", len(stts_runs)))
    for cnt, delta in stts_runs:
        stts_body.extend(struct.pack(">II", cnt, delta))
    stts = _full_box(b"stts", 0, 0, bytes(stts_body))

    # stss (sync sample = frame 1 only, the IDR)
    stss = _full_box(b"stss", 0, 0, struct.pack(">II", 1, 1))

    # stsc (all samples in chunk 1)
    stsc = _full_box(b"stsc", 0, 0, struct.pack(">IIII", 1, 1, len(frames), 1))

    # stsz
    stsz_body = bytearray(struct.pack(">II", 0, len(sample_sizes)))
    for sz in sample_sizes:
        stsz_body.extend(struct.pack(">I", sz))
    stsz = _full_box(b"stsz", 0, 0, bytes(stsz_body))

    # co64 (64-bit chunk offset for safety)
    co64 = _full_box(b"co64", 0, 0, struct.pack(">IQ", 1, chunk_offset))

    stbl = _box(b"stbl", stsd + stts + stss + stsc + stsz + co64)
    minf = _box(b"minf", vmhd + dinf + stbl)
    mdia = _box(b"mdia", mdhd + hdlr + minf)
    trak = _box(b"trak", tkhd + mdia)
    moov = _box(b"moov", mvhd + trak)

    with open(out_path, "wb") as f:
        f.write(ftyp)
        f.write(mdat)
        f.write(moov)
