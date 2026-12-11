# Beam Tree Redundancy in a Toy Recurrent Decoder

A toy gated delta rule beam search on synthetic data that measures how much per-beam recurrent state is redundant. It looks at storage, the copies that global selection forces, and the low rank of each beam's difference from the shared prompt state.

Inspired by Yang et al., OneLA: Scaling Linear-Attention Decoding to Large Beams in Generative Recommendation (arXiv:2609.12399). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/beam-tree-state-redundancy-toy-2399/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| State dimension of the toy layer | 32 |
| Synthetic prompt length (tokens) | 512 |
| Semantic ID levels (tokens per ID) | 4 |
| Largest beam width tested | 512 |
| Full state per beam, total storage (KB) | 2048.0 |
| Shared prompt state plus live records (KB) | 178.6 |
| Transition records on live beam paths | 667 |
| Beam width times depth (records if unshared) | 1536 |
| Fraction of extra state copies at step 3 | 0.744 |
| Largest rank of beam state minus shared state | 3 |
| Rank bound (number of decode transitions) | 3 |
| Every checked rank within its bound | yes |

- In this toy run at beam width 512, storing one full recurrent state per beam took 2048.0 KB, while the shared prompt state plus the transition records on live beam paths took 178.6 KB.
- At that width there were 667 live transition records, compared with 1536 for beam width times depth, because many beams share parts of their paths.
- The fraction of extra state copies forced by global selection at step 3 grew with beam width, from 0.250 at width 8 to 0.744 at width 512.
- For the top 4 beams at width 64, each beam state minus the gated shared state had rank at most 3 after 3 transitions, and every depth stayed within its bound.

## Limits

- Everything runs on synthetic data the script generates, with a tiny one head layer (d = 32) and toy sizes. It does not use the paper's data, models or settings.
- This is a single small run, not a test of the paper's method. It does not measure speed, memory on real hardware, or output quality.
- The rank check covers only the top 4 beams at one beam width (64), so it is a numerical spot check, not a proof.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
