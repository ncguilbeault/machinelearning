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
    private RobustScaler _scaler;
    private bool _converged = false;
    private Tensor _prevMedians;
    public double LearningRateMedian { get; set; } = 0.05;
    public double LearningRateMad { get; set; } = 0.05;
    public double? LearningRateDecay { get; set; } = null;
    public int IterationsPerBatch { get; set; } = 1;
    public double ConvergenceThreshold { get; set; } = 1e-3;
    public IObservable<Tensor> Process(IObservable<Tensor> source)
    {
        return source.Select(x =>
        {
            _scaler ??= new RobustScaler(
                numChannels: (int)x.size(1),
                lr_m: LearningRateMedian,
                lr_s: LearningRateMad,
                decay: LearningRateDecay,
                itersPerBatch: IterationsPerBatch,
                device: x.device
            );

            if (_converged)
                return _scaler.Transform(x);

            var scaled = _scaler.UpdateTransform(x);

            if (_prevMedians is null)
            {
                _prevMedians = _scaler.Medians.clone();
                return scaled;
            }

            var medianChange = _scaler.Medians.sub(_prevMedians).abs().max().to(ScalarType.Float32).item<float>();

            if (medianChange < ConvergenceThreshold)
                _converged = true;

            _prevMedians = _scaler.Medians.clone();

            return scaled;
        }).Finally(() =>
        {
            _scaler?.Dispose();
            _scaler = null;
            _prevMedians?.Dispose();
            _prevMedians = null;
            _converged = false;
        });
    }
}
