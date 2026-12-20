# Streaming (online) use of the final model

`streaming_demo.py` shows how the submitted model runs on a wearable or a phone. It imports
[`wrist_state_classifier.py`](../wrist_state_classifier.py) unchanged and feeds it a real recording in **10 s chunks**. For
every 10 s block it emits two labels:

| label | available | what it uses | official score of this setting |
|---|---|---|---:|
| **provisional** | **0 s** after the block ends | causal HMM forward filter (= `lag` 0) | **72** (v25) |
| **final** | **30 s** after the block ends | forward filter x backward pass over the next 3 blocks (= `lag` 3, submitted) | **74** (v20), **75** with the final runtime (v37) |

A device shows the provisional label at once and corrects it 30 s later if needed. The 30 s look-ahead costs no
responsiveness, only a late correction. This look-ahead is the only one in the pipeline: every feature of
block b uses samples up to the end of block b.

## How to use

```
cd d:/KLILA/wrist_sensor
.venv/Scripts/python.exe streaming/streaming_demo.py                               # 35 min + 2 h, all histories
.venv/Scripts/python.exe streaming/streaming_demo.py --cases 35 --histories 0 --no-memory   # quick check
```

```python
from streaming_demo import StreamingWristStateClassifier
import wrist_state_classifier
s = StreamingWristStateClassifier(wrist_state_classifier.get_model(), history_min=0)   # 0 = keep the whole past (exact)
for chunk, now_ns in device_chunks():          # DataFrame of new rows (DatetimeIndex) + current clock
    for block, label, kind in s.push(chunk, now_ns):
        ...                                    # kind 'provisional' (block just ended) or 'final' (block - 3)
s.push(None, close=True)                       # end of recording: final labels of the last 3 blocks
```

At every chunk the wrapper:
1. appends the rows to a history buffer;
2. recomputes the causal features on the buffer with `wrist_state_classifier.build_features`;
3. runs the ONNX model on the **new block only**;
4. updates the HMM incrementally. Its state is O(1): the forward vector and the probabilities of the last 3
   blocks.

The labels use the same arithmetic as `hmm_decide` and `fill_empty_blocks`.

**History needed.**
- Fixed windows reach back at most **10 min**: the rolling median of 60 blocks in `rank_features`; the other
  windows are 10 s to 5 min.
- The person-relative references are **expanding**: percentile rank, running 10th percentile, and min / max
  since start. The 5 min EMAs decay but never end.
- Exact equality with the offline run therefore needs the whole past (`history_min=0`).
- `history_min=30 / 60` keeps only the last 30 / 60 min. Memory is then bounded, and the references become
  sliding-window references. The cost of that is measured below.

## Results

Measured 2026-11-30 on the laptop of the reports (Intel Alder Lake, Windows 11, Python 3.13), one pinned core,
1 thread. **Another job was using the machine**, so the times are pessimistic. Raw numbers:
[`results.json`](results.json).

Two recordings:
- **35 min**: AEROBIC/f13, 34.8 min, 209 blocks;
- **2 h**: STRESS/f01 + AEROBIC/f01 + ANAEROBIC/f01 joined on one time axis and cut at 120 min (720 blocks,
  one person's day with all three states).

**Latency and memory per 10 s chunk**

| recording | history kept | median (ms) | p95 (ms) | max (ms) | median, last 10 min (ms) | buffer (MB) | scratch (MB) | transient peak median / max (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 35 min | all | 19.2 | 32.0 | 43.2 | 28.5 | 6.1 | 8.6 | 8.4 / 16.7 |
| 35 min | 30 min | 19.8 | 38.2 | 60.8 | 27.2 | 5.3 | 7.3 | 8.3 / 14.4 |
| 2 h | all | 64.2 | 150.0 | 240.9 | 123.4 | 21.1 | 40.2 | 28.9 / 65.4 |
| 2 h | 60 min | 59.4 | 98.4 | 146.9 | 58.8 | 10.6 | 16.4 | 16.5 / 28.9 |
| 2 h | 30 min | 25.4 | 49.0 | 104.5 | 24.8 | 5.3 | 7.3 | 8.2 / 14.4 |

Column notes:
- *buffer* = raw samples kept (5 sensors + timestamps, float64);
- *scratch* = reused work arrays of the module, including the O(blocks^2) uint8 rank matrices;
- *transient peak* = tracemalloc peak inside one `push`.

For comparison, the offline `run()` on the whole recording took 46.7 ms (35 min) and 199.8 ms (2 h) in the same
session.

**Agreement and accuracy**

| recording | history | final vs offline run() (lag 3) | provisional vs offline lag 0 | provisional = final | macro-F1 / acc. final | macro-F1 / acc. provisional |
|---|---|---:|---:|---:|---:|---:|
| 35 min | all | **100 %** | **100 %** | 99.5 % | 1.000 / 1.000 | 0.992 / 0.995 |
| 35 min | 30 min | 100 % | 100 % | 99.5 % | 1.000 / 1.000 | 0.992 / 0.995 |
| 2 h | all | **100 %** | **100 %** | 97.1 % | 0.975 / 0.979 | 0.962 / 0.964 |
| 2 h | 60 min | 99.7 % | 99.4 % | 97.6 % | 0.975 / 0.979 | 0.964 / 0.967 |
| 2 h | 30 min | 98.9 % | 98.9 % | 97.8 % | 0.975 / 0.979 | 0.968 / 0.968 |

These recordings are **training recordings**, so the macro-F1 / accuracy values are in-sample and optimistic.
The columns are there only to compare the streaming settings with each other and with the offline run on the
same blocks. Every final label arrived exactly 30 s after its block ended.

**Reading**
- **Exactness.** With the whole past kept, online = offline in 100 % of blocks, both for the final labels and for
  the provisional labels. This is the end-to-end form of the truncation test: no feature looks ahead.
- **Real time.** One 10 s chunk costs 19-64 ms (medians), i.e. the core is busy 0.2-1.2 % of the time. The
  wrapper recomputes the features over the buffer, so the cost per chunk grows with the history kept. With a
  60 min cap it stays flat at about 59 ms after the first hour.
- **Bounded memory.** A 60 min cap halves the buffer (21.1 -> 10.6 MB) and the scratch (40.2 -> 16.4 MB) at 2 h,
  for 0.3 % of final labels changed and the same F1. A 30 min cap keeps the 2 h case at the cost of a 35 min one
  (25 ms median per chunk, 5.3 MB buffer + 7.3 MB scratch, flat) for 1.1 % of final labels changed and the same
  F1 (0.975). The cap matters only after 30 / 60 min, so official-length
  recordings (15-35 min) are unaffected by a 60 min cap.

**Not done (next steps for a product).**
- A truly incremental feature update: running sums, a sorted buffer for the ranks (O(log n) per block), and
  streaming P10 / min / max states. This would make the cost per chunk constant (~0.2 ms per block amortised in
  the batch run) and the memory independent of the history.
- A personal baseline kept across sessions. The first 2 min of a recording have 26.5 % errors, against about
  12 % after 5 min (crop view, [validation 3.4](../docs/validation_and_experiments.md)).
