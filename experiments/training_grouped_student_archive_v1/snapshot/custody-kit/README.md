# PR77 operational recovery check — tiny invented bytes only

**The existing private storage can return a saved object into PR77's receipt reader without a second persistent copy in the working environment.** This was a real storage round trip, not a local pipe loopback. It was not a production run, a retention guarantee or authorization to transfer model states.

## Evidence

The fixture is deterministic ASCII marked as artificial, with the terminal filename expected by the adapter. It is not a serialized checkpoint. Its 8,193 bytes have SHA-256 `e67729de31cb2abbbc6b852ac5be2391cbe887a2ba6e502273dad7400cc03e0f`. One private upload produced one stored source ID. The 1,641-byte private custody index was saved separately. Both private records remained listed under the authenticated owner's thread after revocation. No private ID, signed URL, source payload, checkpoint or user path is in this package.

| Exercise | Observed |
|---|---|
| First HTTP attempt | Direct-200-only logic refused a 302 redirect. No witness was issued. |
| Source readback after correction | One checked HTTPS storage redirect, HTTP 200, three chunks, maximum 4,096 bytes. The final byte was withheld until size, EOF and digest agreed. |
| Adapter | The original PR77 `guard.receipt` consumed a FIFO on standard input; `guard.witnesses` verified the binding. Presenting just that receipt as a complete 30-arm set was refused. |
| Private metadata | The full stored ID was kept in an owner-only mapping. The witness contains the SHA-256 of its UTF-8 bytes, no newline. Returned private JSON matched the pinned digest, complete mapping, completion record and witness. |
| Later availability | After revoking the first link, a new process used the index and a fresh temporary link to the same saved object. It checked the returned bytes without opening the original source file. |
| Revocation | Source, index and later source links each returned HTTP 404 after the platform confirmed revocation. These probes checked the entry URLs, not the lifetime of any already issued backing-store redirect. |
| Filesystem | Zero matching persistent returned downloads before and after. No file deletion. No real fitting, inference, evaluation-cache access or training-run creation. |

[Aggregate observations](observed.json) · [Initial failure](first-attempt.log) · [Offline tests](tests.log) · [PR77 adapter](https://pub.hyperagent.com/api/published/pbf01MAW7B3VB_0G8CFBXMQY4MKB90/sst-grouped-student-adapter-v1.zip)

## Supported operator process, one terminal at a time

1. At a verified PR77 arm boundary, use the original terminal record and done hash to pin the exact bytes, size and run/arm identity. Preserve the original. Save those exact bytes to the approved private store. Do not publish, use a permanent public link, reuse a prior artifact or identify the file by its generic filename. Check the stored object identity against its actual receipt.
2. Record the private full ID, original digest and size, run and package pins, arm, done hash and terminal step privately. Compute the **reference digest** of the exact stored ID in UTF-8 without a newline, not the SHA of the state and not the SHA of a URL. `guard.receipt` binds these independently. Verify that the identifier is unique in this panel.
3. Request a fresh temporary raw-file delivery for that exact stored object in its owning thread. Anyone holding a valid temporary URL can read it. Use only an approved protected handoff to the feeder's standard input; no URL in a receiver argument, documentation, source control or study log. Tool-call history may retain sensitive input, so the transport channel must be approved for the actual material. Do not use an accumulating disk download. If no adequate handoff is available, stop.
4. The sender in `return_stream.py` accepts the temporary entry URL on standard input. It accepts only an HTTPS platform temporary endpoint followed by at most one checked HTTPS storage redirect, with a new request. It refuses partial or encoded responses, unexpected lengths, missing bytes, excess bytes and digest mismatches. The expected size cannot exceed 13,500,000 bytes. The feeder uses blocks of at most 4,096 bytes plus a final-byte holdback; the receiver has its own bounded buffered reader. This is not a claim that TLS or process memory use is 4,096 bytes. The final valid byte is not forwarded until integrity checks pass. Use the actual trusted service response, never a user-supplied redirect destination.
5. The receiving command for a **future authorized run** is the unmodified PR77 `execute.py witness` with its exact package, parent, training environment, run, target and arm arguments and `--reference-digest`. The sender accepts the receiving command as an argv list after `--`, not a shell expression. `probe.py witness` in this kit is **only** the synthetic receiver. It invokes the same pinned receipt functions on an invented terminal; it does not call PR77's production entry point or relax its checks. Do not substitute the probe for a production witness. Never use a local original as a purported independent backup.
6. Require sender and receiver success, verify the receipt against the latest record, and check the source is unchanged. Revoke temporary access on success **or failure** through the issuing service; confirm denial without following a redirect or reading a payload. If revocation or identity is uncertain, stop and investigate. The feeder is not a storage control plane: it cannot issue or revoke its own links. Never delete evidence to make space. A stalled stream, expired link, incomplete witness or partial phase is not permission to replay training.
7. Archive the private mapping and witness information separately. Read the small index back in bounded memory, verify its full SHA-256 and contents, then keep the **index ID and external digest anchor outside that index** in the private handoff. Store model-independent recovery material (teacher arrays, metadata, code, ledgers and final logs) separately as required. The tiny JSON index is not a substitute for these files. Verify all 30 distinct receipts before any real freeze. Keep every durable record and every original intact.

## Limits

The issued signed retrieval is a temporary bearer path, not an authenticated user session or a private network. Entry-link revocation returned 404. The probe did not establish a contractual retention period, uninterrupted storage for 30 future objects, or what any downstream service does with an already delivered copy. The scaled production CLI, real optimizer payload, real state upload, large transfer latency and per-state provenance all remain conditional on the actual authorized run. Neither the feeder nor the digest alone attests external durability. Preserve the private index and actual storage receipts and enforce the full production gates.

The recorded initial storage guard is 1,458,500,000 bytes. Recheck capacity independently before target generation, before every student, and during recovery. A verified tiny transport is not a storage pass. Pending cleanup approval is not permission to remove anything. No new model studies or scheduled continuation are needed for this test.

## Reproducible offline checks

```sh
sha256sum -c SHA256SUMS
python -B -m unittest -v test_transport
```

The 15 tests reuse only the invented byte pattern and require no storage service, credential, dataset or model. Live transfer requires `requests` and the authorized storage operator. The `probe.py` and `recheck.py` exercises are restricted to the invented example and the pinned adapter. They use an explicit positive revocation signal supplied by the operator, with a bounded timeout; the signal itself is not the denial check. `recheck.py` uses only the anchored private index and a fresh link. The test fixtures and private map are intentionally not bundled here.
