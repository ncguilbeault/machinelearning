# Bonsai.ML.Torch - Neural Networks

The `Bonsai.ML.Torch.NeuralNets` operators define, run and train neural networks in Bonsai. A network is a torch `Module`, which can be loaded from a file, selected from a list of predefined architectures, or built out of layers as a workflow. Modules are trained online with the same optimizers, loss functions and learning rate schedulers as in PyTorch.

These operators are part of the `0.5.0-rc.2` pre-release of the `Bonsai.ML.Torch` package. See the [installation guide](torch-overview.md#installation-guide) for how to install it.

## Bonsai Implementation

The following workflow showcases the core functionality of the neural network operators, by defining a small network and training it online.

:::workflow
![Neural Network Training](~/workflows/NeuralNetworkTraining.bonsai)
:::

The `CreateModule` operator, named `Model`, defines a network with two `Linear` layers separated by a `Relu` activation function. The module is shared through a `BehaviorSubject` called `Model`. The `Optimizer` operator creates an `Adam` optimizer for the parameters of the model, and the `Loss` operator creates a `MeanSquaredError` loss, which is shared as the `Criterion`.

The last branch is the training loop. Operators which refer to a subject by name display that name, so `Forward` appears as `Model.Forward` and `OptimizationStep` as `Optimizer.Step`. Each `Input` goes through the model with the `Forward` operator, and the prediction is paired with its `Target` and goes through the criterion to compute the loss. The `Backward` operator computes the gradients of the loss, `OptimizationStep` updates the parameters of the model, and `ZeroGradient` clears the gradients before the next input.

## Creating Modules

### Layers

Layers are created by a family of operators, one for each kind of layer. Each operator has a property which selects the specific module to create, and the properties of the selected module appear on the operator.

| Operator | Modules |
| --- | --- |
| `LinearModule` | `Linear`, `Bilinear`, `Identity` |
| `ConvolutionModule` | Convolutions and transposed convolutions in one, two and three dimensions, `Fold`, `Unfold` |
| `RecurrentModule` | `RecurrentNeuralNetwork`, `LongShortTermMemory`, `GatedRecurrentUnit` and their cells |
| `TransformerModule` | `Transformer`, encoders, decoders and their layers |
| `ActivationFunction` | `Relu`, `Sigmoid`, `Tanh`, `Softmax`, `Gelu` and other activation functions |
| `NormalizationModule` | Batch, group, instance, layer and local response normalization |
| `PoolingModule` | Maximum, average, power-average, adaptive and fractional pooling, and unpooling |
| `DropoutModule` | Dropout in one, two and three dimensions, alpha dropout |
| `PaddingModule` | Constant, reflection, replication and zero padding |
| `FlattenModule` | `Flatten`, `Unflatten` |
| `SparseModule` | `Embedding`, `EmbeddingBag` |
| `VisionModule` | `Upsample`, `PixelShuffle`, `PixelUnshuffle` |
| `DistanceModule` | `CosineSimilarity`, `PairwiseDistance` |
| `ShuffleModule` | `ChannelShuffle` |

What a layer operator does depends on its input.

- With no input, the operator emits the module, which can then be shared through a subject.
- With an input the module accepts, such as a tensor, the operator creates the module once and passes every input through it.
- With an input which is itself a module taking and returning a single tensor, the operator composes both into a sequential module. A chain of layer operators which starts with no input therefore creates a single sequential module.

### Modules Defined by a Workflow

The `CreateModule` operator creates a module whose forward computation is the workflow it encapsulates. Each `WorkflowInput` receives one input of the module and the `WorkflowOutput` is the result of the module. While the default type for `WorkflowInput` will be `Tensor` inside `CreateModule`, it is possible to change these input types by connecting the data type you want as the input. Connecting a sequence to each `WorkflowInput` gives that input the type of the sequence, and the operator then applies the module to the sequences instead of emitting it. Setting `FreezeInputTypes` to `True` while the sequences are connected declares those types on the inputs, so the sequences can be removed and the operator emits the module again with the frozen input types. Setting it back to `False` returns the inputs to the default type.

Every module created inside the workflow becomes a child of the new module, so its parameters are trained, saved and moved together with it. Components which are not created by a layer operator are added with the following operators.

- `RegisterParameter` turns a tensor into a trainable parameter of the module.
- `RegisterBuffer` adds a tensor to the state of the module without training it.
- `RegisterModule` adds a module created elsewhere, such as a module shared through a subject, as a child of the module.
- `SetModuleAttributes` sets the device and data type of the module, and emits them for the operators inside the workflow which create tensors.

Like the layer operators, `CreateModule` emits the module when it has no input and applies the module when its inputs are connected.

### Loading Modules

The `LoadModuleArchitecture` operator creates a module with one of the predefined architectures, `AlexNet`, `MobileNet` or `Mnist`, and can optionally load weights from the file given by `ModelWeightsPath`.

The `LoadScriptModule` operator loads a TorchScript module from a file, which allows models defined and trained in PyTorch to be used for inference in Bonsai. The module must be exported to TorchScript from Python first.

The `SaveModuleState` and `LoadModuleState` operators write the parameters and buffers of a module to a file and read them back into a module with the same structure.

## Running Inference

The `Forward` operator passes each element of its input through a module. The module is selected by setting the `Name` property to the name of the subject it is shared through. When no name is set, the input must contain pairs of the module input and the module. A module which takes more than one argument takes a tuple with one element for each argument.

Modules such as dropout and batch normalization behave differently during training and evaluation. The `SetTrainingMode` operator switches a module between the `Train` and `Evaluation` modes. Running inference inside an `ObserveWithNoGradientTracking` or `ObserveWithInferenceMode` sequence avoids the cost of tracking gradients.

## Training

Training a module online involves four kinds of objects.

- **Loss.** The `Loss` operator creates a loss module, such as `MeanSquaredError`, `CrossEntropy` or `NegativeLogLikelihood`. A loss is a module, so it is applied with `Forward` to a pair of the prediction and the target.
- **Optimizer.** The `Optimizer` operator creates an optimizer, such as `Adam` or `StochasticGradientDescent`, for the parameters of the module it receives. The `CollectParameters` operator gathers the parameters of several modules so that a single optimizer can train them together.
- **Learning rate scheduler.** The `LearningRateScheduler` operator creates a scheduler for the optimizer it receives, and the `SchedulerStep` operator advances it.
- **Gradients.** The `Backward` operator computes the gradients of a loss tensor with respect to the parameters which produced it. The `OptimizationStep` operator updates the parameters using those gradients, and the `ZeroGradient` operator clears them.

The `OptimizationStep`, `ZeroGradient`, `SchedulerStep` and `SetTrainingMode` operators select the object they act on by the name of its subject, and pass the elements of their input through unchanged. This allows them to be chained one after another in the training loop.

## Running on the GPU

A module and its inputs must be on the same device. A module is created on the GPU by setting the `Device` property of the operator which creates it, or moved there with the `ToDevice` operator, as described in the [Bonsai.ML.Torch overview](torch-overview.md#running-on-the-gpu). A module defined by a workflow is placed on a device with a `SetModuleAttributes` operator inside its workflow.

## Further Examples

The [Examples](~/examples/README.md) tab contains complete workflows for how to use this library, including running pretrained and custom PyTorch models, training an image classifier online, training recurrent neural networks, and more.
