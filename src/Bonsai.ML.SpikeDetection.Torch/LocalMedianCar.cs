using Bonsai;
using System;
using System.ComponentModel;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Reactive.Linq;
using static TorchSharp.torch;
using System.Xml.Serialization;

namespace Bonsai.ML.SpikeDetection.Torch;

/// <summary>
/// Represents an operator that performs local median common average referencing (CAR) on the input signal.
/// </summary>
[Combinator]
[Description("Performs local median common average referencing (CAR) on the input signal.")]
[WorkflowElementCategory(ElementCategory.Transform)]
public class LocalMedianCar
{
    /// <summary>
    /// Gets or sets the axis along which to apply the local median CAR.
    /// </summary>
    [Description("The axis along which to apply the local median CAR.")]
    public int Axis { get; set; } = 0;

    public IObservable<Tensor> Process(IObservable<Tuple<Tensor, List<Tensor>>> source)
    {
        return source.Select(value =>
        {
            var traces = value.Item1;
            var neighbors = value.Item2;
            var axis = Axis;

            using var d = NewDisposeScope();

            var device = traces.device;

            for (int i = 0; i < neighbors.Count; i++)
            {
                var channelNeighbors = neighbors[i];

                var (values, indices) = sort(traces[TensorIndex.Colon, channelNeighbors], axis);
                var n = values.size(axis);
                var medianIndex = (n - 1) / 2;
                var lower = values.select(axis, medianIndex);
                var upper = values.select(axis, medianIndex + 1);
                var median = (lower + upper) / 2;

                traces[TensorIndex.Colon, i] -= median;
            }

            return traces.MoveToOuterDisposeScope();
        });
    }
}
