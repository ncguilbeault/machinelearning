using Bonsai;
using System;
using System.ComponentModel;
using System.Collections.Generic;
using System.Linq;
using System.Reactive.Linq;
using TorchSharp;

namespace Bonsai.ML.SpikeDetection.Torch;

[Combinator]
[Description("")]
[WorkflowElementCategory(ElementCategory.Transform)]
public class MedianCar
{
    [Description("The dimension along which to compute the median. Default is 0.")]
    public int Dimension { get; set; } = 0;

    public IObservable<torch.Tensor> Process(IObservable<torch.Tensor> source)
    {
        return source.Select(value =>
        {
            var dimension = Dimension;

            using var d = torch.NewDisposeScope();
            var (values, indices) = torch.sort(value, dimension);
            var n = values.size(dimension);
            var medianIndex = (n - 1) / 2;
            var lower = values.select(dimension, medianIndex);
            var upper = values.select(dimension, medianIndex + 1);
            var median = (lower + upper) / 2;
            return (value - median.unsqueeze(dimension)).MoveToOuterDisposeScope();
        });
    }
}
