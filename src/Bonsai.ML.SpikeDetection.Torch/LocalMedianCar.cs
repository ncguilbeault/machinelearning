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
    private int _axis = 0;

    /// <summary>
    /// Gets or sets the axis along which to apply the local median CAR.
    /// </summary>
    [Description("The axis along which to apply the local median CAR.")]
    public int Axis
    {
        get => _axis;
        set => _axis = value;
    }

    public IObservable<Tensor> Process(IObservable<Tuple<Tensor, ProbeNeighbors>> source)
    {
        return source.Select(value =>
        {
            var x = value.Item1;
            var probeNeighbors = value.Item2;

            using var d = NewDisposeScope();

            var N = x.size(0);
            var C = x.size(1);
            var Kmax = probeNeighbors.Indices.size(1);

            var idx = probeNeighbors.Indices.unsqueeze(0).expand(N, C, Kmax);
            var xExp = x.unsqueeze(-1).expand(N, C, Kmax);
            var neigh = x.gather(dim: 1, index: idx.reshape(N, C * Kmax))
                        .reshape(N, C, Kmax);

            var m = probeNeighbors.Valid.unsqueeze(0).expand(N, C, Kmax);
            var inf = tensor(double.PositiveInfinity, dtype: x.dtype, device: x.device);
            var neighMasked = where(m, neigh, inf);

            var sorted = sort(neighMasked, dim: -1).values;

            var count = probeNeighbors.Valid.sum(-1, type: ScalarType.Int64);
            var countB = count.unsqueeze(0).expand(N, C);
            var countSafe = clamp(countB, min: 1);

            var k0 = ((countSafe - 1) / 2).to(ScalarType.Int64);
            var k1 = k0 + 1;

            var lower = sorted.gather(-1, k0.unsqueeze(-1)).squeeze(-1);
            var upper = sorted.gather(-1, k1.unsqueeze(-1)).squeeze(-1);

            var isOdd = (countSafe % 2).eq(1);
            var med = where(isOdd, lower, (lower + upper) / 2);

            var y = x - med;
            return y.MoveToOuterDisposeScope();
        });
    }
}
