Assignment 2 NumCompute Stream

This project is a streaming machine learning framework using Python NumPy and matplotlib. It trains data in small chunks and compares a decision tree with an ensemble model.

Folders

numcompute_stream
main code

tests
unit tests

demo
notebook and csv file

benchmark
loop vs vectorised test

Main features

decision tree classifier
ensemble classifier
streaming partial_fit
streaming metrics
custom csv loading
matplotlib graphs
pipeline support

How to install

py -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install numpy matplotlib pytest ipykernel

How to run tests

pytest

Expected result

46 passed

How to run benchmark

python benchmark\benchmark_vectorised.py

How to run demo

Open demo stream_demo.ipynb in VS Code
Select the .venv kernel
Click Run All

Testing note

I tested the project in a fresh folder. All 46 tests passed and the benchmark worked.

Limitations

The models are not as advanced as full machine learning libraries but they show streaming learning using NumPy.