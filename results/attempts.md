# Trial record

The TSV contains every completed 2,400-update fit in the two development
rounds. Each trial uses the same three initializations by seed number.
The final column identifies the round. The JSON at the root records selection
before scoring the separate test set. Timings cover optimizer steps on one
CPU thread, excluding imports, data preparation and scoring.

Two preliminary checks stopped before recording a score.

* The initial implementation compared PyTorch output from before the final
  update to NumPy output from after it. Maximum difference was 0.00442 on
  the smoke test. Both now evaluate the saved parameters on the same batch.
* The first compact input tried to access column 16 of an eight-column
  slice. Commit b97cca7 takes that feature from the unsliced margin.
  It is identical for the first round inputs. No reduced model had trained
  when this error occurred.

The released file is the first initialization of compact-deep. The compact-wide
model had the highest mean. The smaller model was 0.000235 below it, within
the 0.0005 band in the protocol.
