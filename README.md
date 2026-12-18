# DCGAN in PyTorch

A deep convolutional generative adversarial network (DCGAN) that learns to generate 64×64 color sprites from random noise. Built for a graduate deep learning course at the University of Maryland Global Campus.

![Loss curves and generated samples after 50 epochs](figures/dcgan_losses_and_samples.png)

## What's in it

- **Generator:** a 100-dimensional noise vector through four transposed-convolution blocks (batch norm + ReLU) to a 64×64×3 image with a tanh output.
- **Discriminator:** mirrored convolution blocks with batch norm and LeakyReLU, trained with `BCEWithLogitsLoss`.
- **Architecture:** follows the DCGAN design from the *Dive into Deep Learning* textbook (d2l.ai), reimplemented in native PyTorch.

### Stabilization techniques I added

GAN training is notoriously unstable, so the training loop adds three standard techniques:

1. **One-sided label smoothing.** Real images are labeled 0.9 instead of 1.0, so the discriminator doesn't become overconfident.
2. **Decaying instance noise.** Gaussian noise is added to the discriminator's real inputs, starting at σ = 0.1 and fading to zero, which keeps early gradients informative.
3. **Two time-scale learning rates.** The generator learns at 2e-4 and the discriminator at 1e-4, so the discriminator doesn't overpower the generator.

## Results

Training was planned for 100 epochs on a T4 GPU and stopped after 50. The figure above shows the loss curves and samples generated from a fixed noise batch at that point. The generator has learned plausible color palettes, outlines and white backgrounds, but not fine detail. The occasional loss spikes show the adversarial game briefly destabilizing and recovering.

**Next steps:** finish the full 100-epoch run, add a Fréchet Inception Distance (FID) score to measure quality objectively, and try spectral normalization in the discriminator.

## Running it

```bash
pip install torch torchvision matplotlib
jupyter notebook dcgan_pytorch.ipynb
```

The notebook downloads the d2l.ai sprite dataset (about 40,000 images) automatically. A GPU is strongly recommended.

## Author

Caleb Hetrick · M.S. Data Analytics (AI & Machine Learning), University of Maryland Global Campus
