This project implements a Dual Domain Perception Network (DDPN) for detecting knee osteoporosis from X-ray images. It combines a visual image-based branch with a signal-based branch that extracts MFCC and Mel-spectrogram features from radiographic intensity profiles. The model uses severity prior learning, fuzzy fusion, and semi-supervised pseudo-labeling to classify images as Normal or Osteoporosis.
File-wise:
20epochs.py: DDPN training script for 20 epochs, useful for faster testing.
30epochs.py: Same model trained for 30 epochs, a balanced experiment.
50epochs.py: Same model trained for 50 epochs, useful for longer training and better convergence.