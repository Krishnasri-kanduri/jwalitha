"""Minimal EDF reader (no external deps beyond numpy).
Implements enough of the EDF spec to read the Kaneshiro2015 BIDS EDF files:
single sample rate for all signals, no annotation channel.
"""
import numpy as np


def _read_header_field(f, n):
    return f.read(n).decode('ascii', errors='replace').strip()


def read_edf(path):
    with open(path, 'rb') as f:
        version = _read_header_field(f, 8)
        patient_id = _read_header_field(f, 80)
        recording_id = _read_header_field(f, 80)
        start_date = _read_header_field(f, 8)
        start_time = _read_header_field(f, 8)
        header_bytes = int(_read_header_field(f, 8))
        reserved = _read_header_field(f, 44)
        n_records = int(_read_header_field(f, 8))
        record_dur = float(_read_header_field(f, 8))
        ns = int(_read_header_field(f, 4))

        labels = [_read_header_field(f, 16) for _ in range(ns)]
        transducer = [_read_header_field(f, 80) for _ in range(ns)]
        phys_dim = [_read_header_field(f, 8) for _ in range(ns)]
        phys_min = np.array([float(_read_header_field(f, 8)) for _ in range(ns)])
        phys_max = np.array([float(_read_header_field(f, 8)) for _ in range(ns)])
        dig_min = np.array([float(_read_header_field(f, 8)) for _ in range(ns)])
        dig_max = np.array([float(_read_header_field(f, 8)) for _ in range(ns)])
        prefilt = [_read_header_field(f, 80) for _ in range(ns)]
        n_samples = np.array([int(_read_header_field(f, 8)) for _ in range(ns)])
        _reserved2 = [_read_header_field(f, 32) for _ in range(ns)]

        assert f.tell() == header_bytes, (f.tell(), header_bytes)

        # scale factors
        scale = (phys_max - phys_min) / (dig_max - dig_min)
        offset = phys_min - dig_min * scale

        raw = f.read()
    data16 = np.frombuffer(raw, dtype='<i2')
    rec_len = int(n_samples.sum())
    n_full_records = data16.size // rec_len
    data16 = data16[: n_full_records * rec_len].reshape(n_full_records, rec_len)

    # split each record into per-signal chunks
    sig_data = [np.empty((n_full_records, n_samples[i]), dtype=np.float32) for i in range(ns)]
    starts = np.concatenate([[0], np.cumsum(n_samples)])
    for i in range(ns):
        chunk = data16[:, starts[i]:starts[i + 1]].astype(np.float32)
        sig_data[i] = chunk * np.float32(scale[i]) + np.float32(offset[i])

    # EDF+ files may include a non-signal 'EDF Annotations' channel with a
    # different sample count per record; keep only true EEG channels (same
    # sample count as the first channel).
    eeg_idx = [i for i in range(ns) if 'annotation' not in labels[i].lower()
               and n_samples[i] == n_samples[0]]

    sf = n_samples[eeg_idx[0]] / record_dur
    signals = np.stack([sig_data[i].reshape(-1) for i in eeg_idx], axis=0)  # (n_eeg, T)
    eeg_labels = [labels[i] for i in eeg_idx]

    info = dict(
        labels=eeg_labels, sfreq=sf, n_records=n_full_records,
        record_dur=record_dur, start_date=start_date, start_time=start_time,
    )
    return signals, info


if __name__ == '__main__':
    import sys
    sig, info = read_edf(sys.argv[1])
    print('shape', sig.shape, 'sfreq', info['sfreq'], 'labels[:5]', info['labels'][:5])
