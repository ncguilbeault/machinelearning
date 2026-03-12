using System;
using System.ComponentModel;
using System.Reactive.Linq;
using System.Xml.Serialization;
using static TorchSharp.torch;

namespace Bonsai.ML.SpikeDetection.Torch;

[Combinator]
[Description("Applies an approximate MAD scaling transformation to the input tensor using a robust online estimation of the median and MAD.")]
[WorkflowElementCategory(ElementCategory.Transform)]
public class ScaleByMad
{
    public IObservable<Tensor> Process(IObservable<Tensor> source)
    {
        return source.Select(x =>
        {
            var q = tensor(0.5, dtype: x.dtype, device: x.device);
            var median = quantile(x, q, dim: 0);
            var mad = quantile((x - median).abs(), q, dim: 0);
            var scaled = (x - median) / (mad * 1.4826).clamp_min(1e-10);
            return scaled;
        });
    }
}
