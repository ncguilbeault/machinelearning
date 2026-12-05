# Bonsai.ML.Lds.Python - Overview

The `Bonsai.ML.Lds.Python` package provides a Bonsai interface to interact with the [lds_python](https://github.com/joacorapela/lds_python) package, which uses the Kalman filter to infer kinematics and to perform online Bayesian linear regression.

> [!NOTE]
> The package is named `Bonsai.ML.Lds.Python` in the `0.5.0-rc.2` pre-release, which is installed by following the steps for [installing the pre-release](../../index.md#installing-the-pre-release). In version `0.4.1`, which is available from NuGet, the package is named `Bonsai.ML.LinearDynamicalSystems`.

The [Bonsai.ML.Lds.Torch](../Lds.Torch/lds-torch-overview.md) package provides a Kalman filter which runs without Python, with general linear dynamical system models and parameter estimation.

### General Guide

Since the package relies on Bonsai **and** python, both Bonsai and Python installation steps are required. We provide detailed instructions for installing the package in a new environment, for example when adding the package to existing workflows, and seperately provide documentation for how to install/run examples which can be bootstrapped directly from the example folder.

To install the package for integrating with existing workflows, see the [Installation Guide - Windows](lds-installation-guide-windows.md) or the [Installation Guide - Linux](lds-installation-guide-linux.md) sections for more information. To head directly to integrating the package into workflows, see the [Getting Started](lds-getting-started.md) section. To test the specific examples provided, check out the [Examples](~/examples/README.md) tab.
