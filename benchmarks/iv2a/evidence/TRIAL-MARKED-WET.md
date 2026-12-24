# Low-channel independent-day trial-marked reference (conventional lab EEG)

Real BCI Competition IV 2b (BNCI2014-004): nine people, subject-specific first official screening day train, second screening day held out, two classes, three measured bipolar EEG channels. 1120 actual labelled training and 1120 test trials, four seconds at the explicit cue sample. No official day3–5 records analyzed. [Protocol](../TRIAL-MARKED-PROTOCOL.md).

| Method | Balanced accuracy | κ |
|---|---:|---:|
| ep | 50.44% | 0.0087 |
| bp | 50.44% | 0.0087 |
| lda | 50.19% | 0.0037 |

No reliable above-chance result under the deliberately strict first-to-second screening-day split. Participant-level bootstrap 95% interval vs chance: EP/BP −2.78 to +3.13 pp, LDA −1.94 to +2.39 pp. EP and BP had exactly the same accuracy for all subjects; same architecture with a CSP-trained front end, not a raw-waveform EP comparison. Train-only diagnostic resubstitution EP ~70%, LDA ~65% confirms training was not a trivial constant predictor, but is not validation. This does not invalidate published results using pooled calibration days or different feedback paradigms; no optimization on this test was done. A separate held-setting dry experiment is reported independently.