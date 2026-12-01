# Classifying Encrypted MNIST Data

Can a classifier of MNIST 0-1 digits work when the input images are first encrypted with CKKS? 

This project compares two independently trained MNIST 0-1 digit classifiers; one classifier is trained under ordinary MNIST images, while the other is trained on encrypted images with public labels. Both classifiers take two gradient steps on the same 20 training images. The encrypted classifier maintains encryption throughout testing and training, with the learned weights in particular also being encrypted. 

## Results

On 200 test images, both classifiers achieved a 90.0% accuracy, with a largest absolute difference of their scores being 4.117e-04.

| Metric | Result |
|---|---:|
| Plaintext accuracy | 90.0% |
| CKKS accuracy | 90.0% |
| Prediction agreement | 200/200 |
| Maximum absolute score difference | 4.117e-04 |

## Run the training comparison

Tested with Python 3.12 on Apple Silicon.

```bash
python3.12 -m venv .venv-ckks
source .venv-ckks/bin/activate
python -m pip install -r requirements.txt
python compare_training.py
```

The first run downloads MNIST.

## Encrypted inference on all ten digits

A separate experiment trains ReLU and square-activation networks in
plaintext. It then compares plaintext and CKKS evaluation of the same
square-activation model on clean and faded digits.

```bash
python train.py
python ckks_inference.py
python evaluate.py
```

## Follow-up

This is a small test experiment on using FHE to train machine learning models. In the future, one could investigate whether larger datasets can be efficiently trained using FHE, like for example the ImageNet dataset. 
