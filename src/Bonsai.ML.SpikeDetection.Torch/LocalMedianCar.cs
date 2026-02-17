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
    private bool _initialized = false;
    private long _nSamples;
    private long _nChannels;
    private long _Kmax;
    private Tensor _indices;
    private Tensor _mask;
    private Tensor _k0;
    private Tensor _k1;
    private Tensor _isOdd;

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

            if (!_initialized)
            {
                _nSamples = x.size(0);
                _nChannels = x.size(1);
                _Kmax = probeNeighbors.Indices.size(1);

                _indices = probeNeighbors.Indices.unsqueeze(0).expand(_nSamples, _nChannels, _Kmax);
                _mask = probeNeighbors.Valid.unsqueeze(0).expand(_nSamples, _nChannels, _Kmax);

                var count = probeNeighbors.Valid.sum(-1, type: ScalarType.Int64);
                var countB = count.unsqueeze(0).expand(_nSamples, _nChannels);
                var countSafe = clamp(countB, min: 1);

                _k0 = ((countSafe - 1) / 2).to(ScalarType.Int64);
                _k1 = _k0 + 1;

                _isOdd = (countSafe % 2).eq(1);
                _initialized = true;
            }

            var xExp = x.unsqueeze(-1).expand(_nSamples, _nChannels, _Kmax);
            var neigh = x.gather(dim: 1, index: _indices.reshape(_nSamples, _nChannels * _Kmax))
                        .reshape(_nSamples, _nChannels, _Kmax);

            var neighMasked = where(_mask, neigh, double.PositiveInfinity);

            var sorted = sort(neighMasked, dim: -1).values;

            var lower = sorted.gather(-1, _k0.unsqueeze(-1)).squeeze(-1);
            var upper = sorted.gather(-1, _k1.unsqueeze(-1)).squeeze(-1);

            var med = where(_isOdd, lower, (lower + upper) / 2);

            var y = x - med;

            _indices = _indices.MoveToOuterDisposeScope();
            _mask = _mask.MoveToOuterDisposeScope();
            _k0 = _k0.MoveToOuterDisposeScope();
            _k1 = _k1.MoveToOuterDisposeScope();
            _isOdd = _isOdd.MoveToOuterDisposeScope();

            return y.MoveToOuterDisposeScope();
        }).Finally(() =>
        {
            _initialized = false;
            _indices.Dispose();
            _mask.Dispose();
            _k0.Dispose();
            _k1.Dispose();
            _isOdd.Dispose();
        });
    }
}
