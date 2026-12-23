# Handwritten Digit Recognition Using CNN

This repository contains my Python implementation of the research paper:

**"Improved Handwritten Digit Recognition Using Convolutional Neural Networks (CNN)"**

Authors: Savita Ahlawat, Amit Choudhary, Anand Nayyar, Saurabh Singh, and Byungun Yoon.

Published in *Sensors*, 2020, 20(12), 3344.

DOI: https://doi.org/10.3390/s20123344

## Project Description

The purpose of this project is to implement and evaluate Convolutional Neural Network (CNN) architectures for handwritten digit recognition using the MNIST dataset.

The repository includes implementations of the CNN_3L and CNN_4L baseline cases described in the paper, as well as an improved CNN model.

## Project Structure

- `baseline_case1.py` to `baseline_case6.py`: CNN_3L baseline cases.
- `baseline_4l_case1.py` to `baseline_4l_case5.py`: CNN_4L baseline cases.
- `improved_cnn_final.py`: Proposed improved CNN model.

## Dataset

This project uses the MNIST handwritten digit dataset, which contains 60,000 training images and 10,000 test images.

The dataset files are not included in this repository.

Download the four MNIST files and place them in a folder named `Data` in the same directory as the Python scripts:

- `train-images-idx3-ubyte.gz`
- `train-labels-idx1-ubyte.gz`
- `t10k-images-idx3-ubyte.gz`
- `t10k-labels-idx1-ubyte.gz`

Dataset sources:
- https://yann.lecun.com/exdb/mnist/
- https://github.com/cvdfoundation/mnist

## Requirements

- Python 3.12
- TensorFlow
- NumPy
- Matplotlib
- Scikit-learn

Install the required libraries using:

```bash
pip install tensorflow numpy matplotlib scikit-learn
```

## How to Run

Run any Python script from the project directory. For example:

```bash
python baseline_case1.py
```

To run the proposed model:

```bash
python improved_cnn_final.py
```

## Implementation Notes

This repository contains my own Python implementation based on the methodology described in the research paper. It is not the official source code provided by the paper's authors.

Some implementation details and experimental results may differ from the original paper due to differences in the programming environment and implementation.

## Results

The proposed improved CNN model achieved a test accuracy of **99.28%** in my experiments.

The baseline models and their experimental results are also included in this project.
