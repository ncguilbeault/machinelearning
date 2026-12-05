# Bonsai - Machine Learning

The **Bonsai.ML** project is a collection of packages designed to integrate machine learning algorithms with Bonsai. This document provides an overview of the available packages and their functionalities.

## Package Status

This documentation describes version `0.5.0-rc.2`, a pre-release of the `Bonsai.ML` packages built from the [ncguilbeault/machinelearning](https://github.com/ncguilbeault/machinelearning) fork ahead of the official `0.5.0` release. The latest official release is `0.4.1`, which is available from NuGet and documented at [bonsai-rx.org/machinelearning](https://bonsai-rx.org/machinelearning/).

| Package | Status in `0.5.0-rc.2` |
| --- | --- |
| `Bonsai.ML`, `Bonsai.ML.Data`, `Bonsai.ML.Design`, `Bonsai.ML.Python` | Minor fixes since `0.4.1`. |
| `Bonsai.ML.Lds.Python`, `Bonsai.ML.Lds.Python.Design` | Renamed from `Bonsai.ML.LinearDynamicalSystems` and `Bonsai.ML.LinearDynamicalSystems.Design`. |
| `Bonsai.ML.Hmm.Python`, `Bonsai.ML.Hmm.Python.Design` | Renamed from `Bonsai.ML.HiddenMarkovModels` and `Bonsai.ML.HiddenMarkovModels.Design`. |
| `Bonsai.ML.PointProcessDecoder`, `Bonsai.ML.PointProcessDecoder.Design` | Updated to the latest version of the decoder. |
| `Bonsai.ML.Torch`, `Bonsai.ML.Torch-cpu` | Extended with distributions, random number generation, linear algebra operators and neural network modules that are defined and trained as workflows. |
| `Bonsai.ML.Lds.Torch`, `Bonsai.ML.Lds.Torch.Design` | New. |
| `Bonsai.ML.Pca.Torch` | New. |

> [!WARNING]
> Pre-release packages can change before the official release. Workflows saved with `0.4.1` or `0.5.0-rc.1` may need to be updated, because packages and operators have been renamed.

### Installing the pre-release

The pre-release packages are not published to NuGet. They are attached to the [v0.5.0-rc.2 release](https://github.com/ncguilbeault/machinelearning/releases/tag/v0.5.0-rc.2) on GitHub.

1. Download the `.nupkg` files from the release into a folder.
2. Open the package manager in Bonsai, click the settings button and add the folder as a package source.
3. Select the new package source, check `Include prerelease` and install the packages.

Some packages require additional installation steps. Refer to the specific package section of the documentation for detailed installation guides.

## Core Packages

- **Bonsai.ML**
    Provides common tools and functionality.

- **Bonsai.ML.Design**
    Provides common tools and functionality for visualizers and editor features.

- **Bonsai.ML.Data**
    Provides common tools and functionality for working with data.

- **Bonsai.ML.Python**
    Provides common tools and functionality for C# packages to interface with Python.

## Available Packages

### Bonsai.ML.Lds.Python
Facilitates inference using linear dynamical systems (LDS). It interfaces with the [lds_python](https://github.com/joacorapela/lds_python) package using the [Bonsai - Python Scripting](https://github.com/bonsai-rx/python-scripting) library.

- **Bonsai.ML.Lds.Python.Kinematics**
    Supports the use of the Kalman Filter for inferring kinematic data.

- **Bonsai.ML.Lds.Python.LinearRegression**
    Utilizes the Kalman Filter to perform online Bayesian linear regression.

### Bonsai.ML.Lds.Python.Design
Visualizers and editor features for the Lds.Python package.

### Bonsai.ML.Hmm.Python
Facilitates inference using Hidden Markov Models (HMMs). It interfaces with the [ssm](https://github.com/lindermanlab/ssm) package using the [Bonsai - Python Scripting](https://github.com/bonsai-rx/python-scripting) library.

- **Bonsai.ML.Hmm.Python.Observations**
    Provides functionality for specifying different types of observations.

- **Bonsai.ML.Hmm.Python.Transitions**
    Provides functionality for specifying different types of transition models.

### Bonsai.ML.Hmm.Python.Design
Visualizers and editor features for the Hmm.Python package.

### Bonsai.ML.PointProcessDecoder
Interfaces with the [PointProcessDecoder](https://github.com/ncguilbeault/PointProcessDecoder) package which can be used for decoding neural activity and other point processes.

### Bonsai.ML.PointProcessDecoder.Design
Visualizers and editor features for the PointProcessDecoder package.

### Bonsai.ML.Torch
Interfaces with the [TorchSharp](https://github.com/dotnet/TorchSharp) package, a C# wrapper around the torch library. Provides tooling for manipulating tensors, performing linear algebra, sampling from distributions, training and inference with deep neural networks, and more.

### Bonsai.ML.Torch-cpu
Combines the Torch package with the LibTorch libraries needed to run on the CPU.

### Bonsai.ML.Lds.Torch
Linear dynamical systems implemented using the `Bonsai.ML.Torch` package for online filtering and smoothing of latent states and parameter estimation.

### Bonsai.ML.Lds.Torch.Design
Visualizers for the Lds.Torch package.

### Bonsai.ML.Pca.Torch
Batch, probabilistic and online principal component analysis (PCA) implemented using the `Bonsai.ML.Torch` package.

## Development Roadmap
The ultimate goal of the `Bonsai.ML` project is to bring powerful machine learning tools into Bonsai to enable intelligent experimental control. To achieve this, our plan is to incorporate several different packages, models, frameworks, and language integrations. You can follow our progress by going to the [Bonsai ML development roadmap](https://github.com/orgs/bonsai-rx/projects/7).

## Feedback and Contributions
`Bonsai.ML` is an open-source project and we welcome contributions and feedback from the community. If you have any comments or questions, or require assistance, please feel free to open an issue on the [GitHub repo](https://github.com/bonsai-rx/machinelearning). If you would like to contribute to the project, please see our [Contributor Guide](https://bonsai-rx.org/contribute/). By contributing to our project, we also expect you to uphold our community [Code of Conduct](https://bonsai-rx.org/code-of-conduct).

## Acknowledgments

Development of the Bonsai.ML package is supported by the Biotechnology and Biological Sciences Research Council [grant number BB/W019132/1].