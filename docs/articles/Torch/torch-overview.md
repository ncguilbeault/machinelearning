# Bonsai.ML.Torch - Overview

The Torch package provides a Bonsai interface to interact with [TorchSharp](https://github.com/dotnet/TorchSharp). This package adds powerful functionality into Bonsai, namely the ability to perform tensor manipulations, type conversions, complex linear algebra, deep neural networks, and support for GPU processing.

## Installation Guide

The `Bonsai.ML.Torch` package can be installed through the Bonsai package manager and depends on the `TorchSharp` library. Additionally, running the package requires installing the specific torch DLLs needed for your desired application. The steps for installing these are outlined below.

The operators for distributions, random number generation, linear algebra and neural networks described in this article are part of the `0.5.0-rc.2` pre-release. Follow the steps for [installing the pre-release](../../index.md#installing-the-pre-release) to install this version of the package.

### Running on the CPU 
The `Bonsai.ML.Torch-cpu` package combines `Bonsai.ML.Torch` with the LibTorch libraries needed to run on the CPU. It should only be installed if you are looking to run on the CPU only. You should not install the `Bonsai.ML.Torch-cpu` package if you plan to run a CUDA-compatible GPU device. For GPU support, you should follow the instructions outlined in the [next section](#running-on-the-gpu).

### Running on the GPU
To run torch on the GPU, you first need to ensure that you have a CUDA compatible device installed on your system. 

Next, you must follow the [CUDA installation guide for Windows](https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/index.html) or the [guide for Linux](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html). Please make sure to install the correct CUDA version ([v12.1](https://developer.nvidia.com/cuda-12-1-0-download-archive)), as `TorchSharp` currently only supports this version.

Next, you need to install the `cuDNN v9` library following the [guide for Windows](https://docs.nvidia.com/deeplearning/cudnn/latest/installation/windows.html) or the [guide for Linux](https://docs.nvidia.com/deeplearning/cudnn/latest/installation/linux.html). Again, you need to ensure you have the correct version installed (v9). You should consult [nvidia's support matrix](https://docs.nvidia.com/deeplearning/cudnn/latest/reference/support-matrix.html) to ensure the versions of CUDA and cuDNN you installed are compatible with your specific OS, graphics driver, and hardware.

Once complete, you need to install the CUDA-compatible torch libraries and place them into the correct location. You can download the libraries from [the PyTorch website](https://pytorch.org/get-started/locally/) with the following options selected:

- PyTorch Build: Stable (2.5.1)
- OS: [Your OS]
- Package: LibTorch
- Language: C++/Java
- Compute Platform: CUDA 12.1

Finally, extract the zip folder and copy the contents of the `lib` folder into the `Extensions` folder of your bonsai installation directory.

> [!NOTE]
> The PyTorch website may not display older versions of the package compatible with CUDA 12.1. Here is a [direct link](https://download.pytorch.org/libtorch/cu121/libtorch-cxx11-abi-shared-with-deps-2.5.1%2Bcu121.zip) to the compatible Windows PyTorch version.

## Getting Started

The `Bonsai.ML.Torch` package primarily provides tooling and functionality for users to interact with and manipulate `Tensor` objects, the core data type of torch which underlies most advanced operations. On top of tensors, the package provides operators for linear algebra, random number generation and probability distributions, and for defining, running and training neural networks. Neural networks are described in their own article, [Neural Networks](torch-neural-networks.md).

## Tensor Operations

The package provides several ways to work with tensors.

- **Creating tensors.** Tensors can be initialized with operators such as `Ones`, `Zeros`, `Eye`, `ARange` and `LinSpace`, created from .NET data types, arrays and images with `ToTensor`, or defined with Python-like syntax using `CreateTensor`, for example `[[1, 2], [3, 4]]`.
- **Converting tensors.** Tensors are converted back to .NET types with `ConvertToArray`, which flattens the tensor into a one-dimensional array, `ConvertToNDArray`, which preserves the shape of the tensor, and `ConvertToItem`, which returns the value of a tensor with a single element. `ToImage` and `ToMat` convert tensors to the OpenCV types used by the Bonsai vision packages, and `ConvertScalarType` changes the data type of the elements.
- **Indexing and shaping.** The `Index` operator selects part of a tensor using Python-style indices such as `...,3:5,:`, and `Set` assigns a value at an index. `Reshape`, `View`, `Permute`, `Tile`, `Concat` and `Stack` change the shape of tensors or combine them.
- **Buffering.** `Bind` collects the tensors of a sequence into batches along the first dimension, and `Unbind` splits each tensor into a sequence of tensors along a dimension.
- **Arithmetic.** Tensors work with the arithmetic operators of Bonsai, for example `Zip` followed by `Multiply`, and `MatrixMultiply` computes the matrix product of two or more tensors.
- **Saving and loading.** `SaveTensor` and `LoadTensor` write a tensor to a file and read it back.

The `Tensor` object also has many methods which can be called from an `ExpressionTransform`, for example `it.sum()` to sum a tensor or `it.T` to transpose it.

> [!NOTE]
> Calling tensor methods from an `ExpressionTransform` requires version `2.9.0` of the `Bonsai.Scripting.Expressions` package. Version `2.10.0` does not support certain method calls.

## Linear Algebra

The `Bonsai.ML.Torch.LinearAlgebra` operators cover the common matrix computations, including `Inverse`, `Determinant`, `Norm` and `MatrixRank`, the `CholeskyDecomposition`, `QRDecomposition`, `EigenvalueDecomposition` and `SingularValueDecomposition`, and the solvers `LeastSquares`, `TensorSolve` and `SolveTriangular`. Operators which compute more than one tensor return a result with a named member for each of them.

## Random Numbers and Distributions

The `Bonsai.ML.Torch.Random` operators create tensors of random numbers. `Normal` and `Uniform` sample floating point values, `UniformIntegers` samples integers and `Permutation` creates a random ordering. Each of these operators has a `Size` property, which is the shape of the tensor to create. `Normal`, `Uniform` and `UniformIntegers` can also take a tensor as their input, in which case the samples have the shape of that tensor and the `Size` is not used. Set the `Size` whenever the input is not a tensor of the wanted shape.

Random numbers are reproducible when the seed is set. `ManualSeed` sets the global seed and `CreateGenerator` creates a separate generator, which can be mapped to the `Generator` property of the other operators.

The `Bonsai.ML.Torch.Distributions` operators create probability distributions, such as `MultivariateNormal`, `Bernoulli`, `Categorical` and `Poisson`. A distribution is used with the `Sample`, `RSample`, `LogProbability`, `CumulativeDistributionFunction` and `InverseCumulativeDistributionFunction` operators.

## Running on the GPU

Users must be explicit about running computations on the GPU. First, the `InitializeTorchDevice` operator must run with its `DeviceType` set to `CUDA` on a computer with a CUDA-compatible GPU. If successful, the operator will return a `Device` object representing the GPU. Afterwards, tensors can either be created directly on the GPU by setting the `Device` property of the operator creating them, or moved to the GPU using the `ToDevice` operator, which also moves modules. For most tensor operations to work, all of the tensors involved must be present on the same device.

## Managing Memory

Tensors hold memory outside of the .NET runtime, which is only released when the tensor is disposed. A workflow which creates many tensors for each element of a sequence can therefore use a growing amount of memory, particularly on the GPU. The `NewDisposeScope` operator encapsulates a workflow and disposes the tensors it creates for each input, except the tensors in its output. Inside a scope, `MoveToOuterDisposeScope` and `DetachFromDisposeScope` keep a tensor alive after the scope ends.

Computations which do not need gradients run faster and use less memory when gradient tracking is disabled. The `ObserveWithNoGradientTracking` and `ObserveWithInferenceMode` operators disable gradient tracking for the operators which follow them, and `ObserveWithGradientTracking` enables it again.

## Further Examples

The [Examples](~/examples/README.md) tab contains complete workflows which use the package, and include defining and training deep neural networks, behavioral models, dimensionality reduction, regression, and modelling linear dynamical systems.
