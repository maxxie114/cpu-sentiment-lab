# Final additive post-run corrections

Apply this package after the previously delivered symmetric-study source/report archive. It includes the earlier timing erratum and the newer metadata-manifest/test-coverage erratum; use this combined package **instead of** applying the timing-only ZIP separately. Add `overlay/` paths to the repository and place the audit JSON and post-run test log alongside study reports. Do not overwrite any existing file: if a destination already exists, compare bytes and ask before replacing it.

These are post-run records and two post-run tests. They do not change the original code, public precommit, selection, models, checkpoints or result, and do not turn the published protocol into a blind or independently timestamped preregistration.
